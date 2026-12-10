"""Erg screen OCR: YOLO screen detection -> perspective warp -> PaddleOCR table reading.

Pipeline for each image:
    1. screen_finder      - YOLO finds the erg screen, we crop it and warp it to a square
    2. create_table       - find the horizontal / vertical grid lines of the results table
    3. preform_ocr_table  - OCR every table cell and assemble a CSV string

Usage:
    python run_ocr.py [--images images] [--out results] [--device gpu:0]
"""
import argparse
import glob
import os
import re
from datetime import timedelta

import cv2
import numpy as np
from paddleocr import TextRecognition
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_SIZE = 640  # YOLO inference size

MONTHS = {
    'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'
}


# ----------------------------------------------------------------------------
# Sliding-window row/column searches (used to snap grid lines onto real edges)
# ----------------------------------------------------------------------------

def valid_window_and_image(gray_image, window_size):
    """Checks the window size is odd/positive and the image is a 2D numpy array."""
    if window_size % 2 == 0 or window_size < 1:
        print("Error: window_size must be an odd positive integer.")
        return False
    if not isinstance(gray_image, np.ndarray) or len(gray_image.shape) != 2:
        print("Error: Invalid image input. Please provide a 2D grayscale image as a NumPy array.")
        return False
    return True


def find_min_sum_row(gray_image, start_row, end_row, window_size):
    """
    Slides a window of `window_size` rows over [start_row, end_row] and returns
    the middle row of the window whose pixel sum is smallest (the darkest line).
    Returns -1 on invalid input or if the window runs off the image.
    """
    if not valid_window_and_image(gray_image, window_size):
        return -1

    min_sum = float('inf')
    min_row = -1

    for i in range(start_row, end_row - window_size + 2):
        window_sum = 0
        for j in range(window_size):
            if i + j < gray_image.shape[0]:  # row must be inside the image
                window_sum += np.sum(gray_image[i + j])
            else:
                print("Row index out of bounds")
                return -1

        if window_sum < min_sum:
            min_sum = window_sum
            min_row = i + window_size // 2

    return min_row


def find_max_sum_row(gray_image, start_row, end_row, window_size):
    """
    Same as find_min_sum_row, but returns the middle row of the window whose
    pixel sum is largest (the brightest line).
    """
    if not valid_window_and_image(gray_image, window_size):
        return -1

    max_sum = float('-inf')
    max_row = -1

    for i in range(start_row, end_row - window_size + 2):
        window_sum = 0
        for j in range(window_size):
            if i + j < gray_image.shape[0]:  # row must be inside the image
                window_sum += np.sum(gray_image[i + j])
            else:
                print("Row index out of bounds")
                return -1

        if window_sum > max_sum:
            max_sum = window_sum
            max_row = i + window_size // 2

    return max_row


def find_max_sum_col(gray_image, start_col, end_col, window_size, row_bound=None):
    """
    Slides a window of `window_size` columns over [start_col, end_col] and returns
    the middle column of the window with the largest pixel sum.
    `row_bound` is an optional (min_row, max_row) that limits which rows are summed.
    Returns -1 on invalid input.
    """
    if not valid_window_and_image(gray_image, window_size):
        return -1

    min_row = 0
    max_row = gray_image.shape[0]
    if row_bound:
        min_row, max_row = row_bound
        if not (0 <= min_row < max_row <= gray_image.shape[0]):
            print("Error: Invalid row bounds.")
            return -1

    max_sum = float('-inf')
    max_col = -1

    for i in range(start_col, end_col - window_size + 2):
        window_sum = 0
        for j in range(window_size):
            if 0 <= i + j < gray_image.shape[1]:  # column must be inside the image
                window_sum += np.sum(gray_image[min_row:max_row, i + j])
            else:
                print("Column index out of bounds")
                return -1

        if window_sum > max_sum:
            max_sum = window_sum
            max_col = i + window_size // 2

    return max_col


# ----------------------------------------------------------------------------
# Text cleanup / parsing
# ----------------------------------------------------------------------------

def proper_time_format(time_str):
    """Rebuilds an OCR'd time like '12345' into 'M:SS.s' ('1:23.4' style, tenths last)."""
    # Rest values start with 'r' and are left alone
    if time_str and time_str[0] == 'r':
        return time_str

    # Strip everything except digits, colons, periods and 'r'
    clean = ''.join(c for c in time_str if c.isdigit() or c in [':', '.', 'r'])
    digits = ''.join(filter(str.isdigit, clean))

    if len(digits) < 2:
        print('incorrect num digits:', digits)
        return clean

    # last digit is tenths
    decimal_part = '.' + digits[-1]
    pre_decimal_digits = digits[:-1]

    # split into 2-digit blocks from the right
    parts = []
    i = len(pre_decimal_digits)
    while i > 0:
        if i >= 2:
            parts.insert(0, pre_decimal_digits[i - 2:i])
            i -= 2
        else:
            parts.insert(0, pre_decimal_digits[:i])
            i = 0

    if len(parts) == 1:
        parts.insert(0, ':')

    formatted = ':'.join(parts) + decimal_part

    # collapse any accidental double-colons
    while '::' in formatted:
        formatted = formatted.replace('::', ':')

    return formatted


def normalize_date(date_str):
    """Turns OCR'd dates like 'Jan202026' / 'Jan 20 2026' into 'Jan 20 2026'.
    Returns the input unchanged if it doesn't look like a date."""
    # Remove every space / punctuation character
    compact = re.sub(r'[^A-Za-z0-9]', '', date_str)

    # Must be exactly: 3 letters, 2 digit day, 4 digit year
    m = re.fullmatch(r'([A-Za-z]{3})(\d{2})(\d{4})', compact)
    if not m:
        return date_str

    mon, day_s, year = m.groups()
    mon = mon.title()  # e.g. "nov" -> "Nov"

    if mon not in MONTHS:
        return date_str

    return f"{mon} {day_s} {year}"


def parse_time_string(s):
    """Parses h:mm:ss.ms, mm:ss.ms, :ss.ms or ss.ms strings into a timedelta."""
    s = s.strip().lstrip(':')  # drop whitespace and a leading colon
    parts = s.split(':')

    if len(parts) == 3:
        h, m, sec = parts
        return timedelta(hours=int(h), minutes=int(m), seconds=float(sec))
    elif len(parts) == 2:
        m, sec = parts
        return timedelta(minutes=int(m), seconds=float(sec))
    elif len(parts) == 1:
        return timedelta(seconds=float(parts[0]))
    else:
        raise ValueError(f"Invalid time format: {s}")


def num_rows_in_table(workout_type, cell_to_text):
    """
    Works out how many data rows the table has from the workout description.
    Returns (num_rows, rest_row) where rest_row is 1 if a trailing rest row exists,
    or (None, None) if the row count can't be determined (e.g. variable intervals).
    """
    if 'v' in workout_type:
        # vertical workout
        return (None, None)

    elif 'x' in workout_type:
        # interval workout, e.g. "3x2500m"
        num_intervals = int(workout_type.split('x')[0])
        if num_intervals >= 8:
            return (None, None)
        return (num_intervals, 1)

    elif 'm' in workout_type:
        # distance workout: rows = total meters / meters per split
        total_meters = int(cell_to_text[(4, 1)])
        if cell_to_text[(6, 1)] == '':
            return (total_meters // int(cell_to_text[(5, 1)]), 0)
        meter_split = int(cell_to_text[(6, 1)]) - int(cell_to_text[(5, 1)])
        return (total_meters // meter_split, 0)

    elif ':' in workout_type:
        # time workout: rows = total time / time per split
        total_time = parse_time_string(cell_to_text[(4, 0)])
        time_split = parse_time_string(cell_to_text[(5, 0)])
        if cell_to_text[(6, 0)] == '':
            return (total_time // time_split, 0)
        time_split = parse_time_string(cell_to_text[(6, 0)]) - time_split
        num_rows = total_time // time_split
        if total_time % time_split != timedelta(0, 0):
            num_rows += 1
        return (num_rows, 0)

    else:
        return (None, None)


# ----------------------------------------------------------------------------
# Step 1: find the screen and warp it flat
# ----------------------------------------------------------------------------

def detect_screen_box(model, img):
    """Runs YOLO and returns the first detected box as (x1, y1, x2, y2)."""
    results = model.predict(source=img, conf=0.25, imgsz=IMG_SIZE, verbose=False)
    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)  # shape: (N, 4)
    return boxes[0]


def crop_with_padding(img, box, epsilon):
    """Crops the box out of the image, with `epsilon` extra pixels so the screen edges are captured."""
    x1, y1, x2, y2 = box
    x1_pad = max(0, x1 - epsilon)
    y1_pad = max(0, y1 - epsilon)
    x2_pad = min(img.shape[1], x2 + epsilon)
    y2_pad = min(img.shape[0], y2 + epsilon)
    return img[y1_pad:y2_pad, x1_pad:x2_pad]


def screen_edge_map(crop):
    """Heavy blur + Sobel gradient magnitude + threshold -> binary edge map of the screen outline."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (41, 41), 0)

    grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    grad_magnitude = cv2.magnitude(grad_x, grad_y)
    grad_magnitude = cv2.convertScaleAbs(grad_magnitude)
    _, edges = cv2.threshold(grad_magnitude, 4, 255, cv2.THRESH_BINARY)
    return edges


def large_hull_points(edges, crop_area):
    """Collects the convex-hull points of every contour covering more than 30% of the crop."""
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    points = []
    for cnt in contours:
        hull = cv2.convexHull(cnt)
        if cv2.contourArea(hull) > 0.3 * crop_area:
            for point in hull:
                points.append(point[0])
    return points


def find_screen_corners(points, w, h):
    """Of the contour points, picks the one closest to each corner of the crop.
    Returns (top_left, top_right, bottom_right, bottom_left), or None if no points were found."""
    corners = [np.array([0, 0]), np.array([w, 0]), np.array([w, h]), np.array([0, h])]
    points_array = np.array(points)
    try:
        return [points_array[np.argmin(np.linalg.norm(points_array - corner, axis=1))]
                for corner in corners]
    except Exception:
        return None


def warp_to_square(crop, corners):
    """Perspective-warps the quadrilateral given by `corners` into a square image."""
    top_left, top_right, bottom_right, bottom_left = corners
    src = np.array([top_left, top_right, bottom_right, bottom_left], dtype="float32")

    # square side = the longest side of the quadrilateral
    w1 = np.linalg.norm(top_right - top_left)
    w2 = np.linalg.norm(bottom_right - bottom_left)
    h1 = np.linalg.norm(bottom_left - top_left)
    h2 = np.linalg.norm(bottom_right - top_right)
    side = int(np.round(max(w1, w2, h1, h2)))

    # destination coords for a perfect square
    dst = np.array([
        [0,      0],       # top-left
        [side - 1, 0],     # top-right
        [side - 1, side - 1],  # bottom-right
        [0,      side - 1]     # bottom-left
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(crop, M, (side, side))


def screen_finder(img_path, model, epsilon=75):
    """Loads an image, finds the erg screen with YOLO and returns (crop, warped).
    If the screen outline can't be found, the crop is returned for both."""
    img = cv2.imread(img_path)
    box = detect_screen_box(model, img)
    crop = crop_with_padding(img, box, epsilon)

    edges = screen_edge_map(crop)
    h, w = crop.shape[:2]
    points = large_hull_points(edges, h * w)

    corners = find_screen_corners(points, w, h)
    if corners is None:
        print("ERROR: screen not found")
        return crop, crop

    return crop, warp_to_square(crop, corners)


# ----------------------------------------------------------------------------
# Step 2: find the table grid in the warped screen
# ----------------------------------------------------------------------------

def warped_edge_map(warped_gray):
    """Blur + Sobel + adaptive threshold -> binary edge map used for line detection."""
    blurred = cv2.GaussianBlur(warped_gray, (5, 5), 3)
    grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    grad_magnitude = cv2.magnitude(grad_x, grad_y)
    grad_magnitude = grad_magnitude.astype(np.uint8)
    grad_magnitude = cv2.GaussianBlur(grad_magnitude, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(grad_magnitude, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 3, 0)
    return thresh.astype(np.uint8)


def estimate_header_line_y(warped_gray, h):
    """Uses Hough lines to estimate the y position of the line just above the table header.
    Falls back to a fixed fraction of the image height if no suitable line is found."""
    edges = warped_edge_map(warped_gray)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180,
                            threshold=25, minLineLength=150, maxLineGap=7)

    # keep near-horizontal lines that sit close to where the header line should be
    angle_thresh = 25
    est = int(0.3956043956043956 * h)
    ys = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            theta = np.degrees(np.arctan2((y2 - y1), (x2 - x1)))
            is_horizontal = abs(theta) < angle_thresh or abs(abs(theta) - 180) < angle_thresh
            y = (y1 + y2) / 2
            if is_horizontal and est - 40 < y < est + 40:
                ys.append(y)

    if not ys:
        print('no hor found')
        return est
    return int(sum(ys) / len(ys))


def create_table(warped):
    """
    Finds the table grid of the warped screen.
    Returns (horizontal, vertical): sorted y positions of the row lines and
    sorted x positions of the column lines.
    """
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    h, w = warped.shape[:2]

    # Anchor everything to the header line, snapped onto the darkest nearby row
    init_y = estimate_header_line_y(warped_gray, h)
    certain_y = find_min_sum_row(warped_gray, init_y - 7, init_y + 7, 3)

    # Lines above the table (all placed relative to the header line)
    upper = certain_y - int(0.08058608058608059 * h)
    date_col_name = certain_y - int(0.15384615384615385 * h)
    workout_date = certain_y - int(0.21978021978021978 * h)
    view_detail_workout = certain_y - int(0.30036630036630035 * h)

    # Vertical lines: guess x positions, then snap the first three to real edges
    vert1 = w * 0.326996336996337
    vert2 = w * 0.5138095238095238
    vert3 = w * 0.7042857142857143
    vert4 = w * 0.7984249084249084
    vert1 = find_max_sum_col(warped_gray, int(vert1) - 40, int(vert1) + 40, 39, (upper, h))
    vert2 = find_max_sum_col(warped_gray, int(vert2) - 40, int(vert2) + 40, 39, (upper, h))
    vert3 = find_max_sum_col(warped_gray, int(vert3) - 40, int(vert3) + 40, 39, (upper, h))
    vert0 = int(0.05 * w)

    # Each line is stored as a pair of points; only the position along its axis matters
    hor_lines = [
        [(0, upper), (w, upper)],
        [(0, int(date_col_name)), (w, int(date_col_name))],
        [(0, int(workout_date)), (int(vert2) + 40, int(workout_date))],
        [(0, certain_y), (w, certain_y)],
        [(0, int(view_detail_workout)), (w, int(view_detail_workout))],
    ]

    # Row lines below the header: step down by one row height, snapping each onto the brightest line
    delta = int(0.06593406593406594 * h)
    certain_y += delta
    while True:
        better_y = find_max_sum_row(warped_gray, int(certain_y) - 24, int(certain_y) + 24, 25)
        if better_y != -1:
            certain_y = better_y
        hor_lines.append([(0, certain_y), (w, certain_y)])
        certain_y += delta
        if certain_y > h:
            break

    vert_lines = [
        [(int(vert1), int(date_col_name)), (int(vert1), h)],
        [(int(vert2), 0), (int(vert2), h)],
        [(int(vert3), int(date_col_name)), (int(vert3), h)],
        [(int(vert4), int(date_col_name)), (int(vert4), h)],
    ]

    # Image border lines
    hor_lines.append([(0, 0), (0, w)])
    hor_lines.append([(h, 0), (h, w)])
    vert_lines.append([(vert0, 0), (vert0, h)])

    horizontal = sorted(set([pt1[1] for pt1, pt2 in hor_lines]))
    vertical = sorted(set([pt1[0] for pt1, pt2 in vert_lines]))
    return horizontal, vertical


# ----------------------------------------------------------------------------
# Step 3: OCR the cells and build the CSV
# ----------------------------------------------------------------------------

def crop_cell(warped, x1, x2, y1, y2, epsilon):
    """Crops a table cell out of the warped image with `epsilon` pixels of padding."""
    hei, wid = warped.shape[:2]
    y1_pad = max(0, y1 - epsilon)
    y2_pad = min(hei, y2 + epsilon)
    x1_pad = max(0, x1 - epsilon)
    x2_pad = min(wid, x2 + epsilon)
    return warped[y1_pad:y2_pad, x1_pad:x2_pad]


def read_first_text(ocr, cell_img, conf):
    """OCR for the wide header cells: returns the first result scoring above `conf`."""
    for res in ocr.predict(cell_img):
        if res['rec_score'] > conf:
            return res['rec_text']
    return ""


def read_best_text(ocr, cell_img, conf):
    """OCR for table cells: blurs the cell and returns the highest scoring result above `conf`."""
    cell_img = cv2.GaussianBlur(cell_img, (5, 5), 0)
    text = ""
    best_score = conf
    for res in ocr.predict(cell_img):
        if res['rec_score'] > best_score:
            text = res['rec_text']
            best_score = res['rec_score']
    return text


def read_cells(warped, ocr, horizontal, vertical, conf, epsilon=16):
    """OCRs every cell of the table. Returns {(row, col): text}."""
    cell_to_text = dict()

    for i in range(len(horizontal) - 1):
        for j in range(len(vertical) - 1):
            y1, y2 = horizontal[i], horizontal[i + 1]

            if i in (1, 2) and j == 0:
                # workout description (row 1) and date (row 2) span the first two columns
                cell_img = crop_cell(warped, 0, vertical[2], y1, y2, epsilon)
                text = read_first_text(ocr, cell_img, conf)
            elif i in (1, 2) and j == 1:
                # already covered by the wide cell above
                continue
            else:
                cell_img = crop_cell(warped, vertical[j], vertical[j + 1], y1, y2, epsilon)
                text = read_best_text(ocr, cell_img, conf)

            cell_to_text[(i, j)] = text

    return cell_to_text


def set_column_headers(cell_to_text):
    """Fills in the column header row (row 3) based on what the screen shows
    (/500m + s/m for a normal erg, /1000m + rpm for a bike erg, watt otherwise)."""
    cell_to_text[(3, 0)] = "time"
    cell_to_text[(3, 1)] = "meter"
    header = cell_to_text.get((3, 2), "")

    if "5" in header:
        cell_to_text[(3, 2)] = "/500m"
        cell_to_text[(3, 3)] = "s/m"
    elif "1" in header or "000" in header:
        cell_to_text[(3, 2)] = "/1000m"
        cell_to_text[(3, 3)] = "rpm"
    else:
        cell_to_text[(3, 2)] = "watt"
        # watt screens show either s/m or rpm; a big number in the first data row means rpm
        try:
            tester = int(cell_to_text.get((4, 3), 0))
        except ValueError:
            tester = 0
        cell_to_text[(3, 3)] = "rpm" if tester > 50 else "s/m"


def clean_data_cells(cell_to_text):
    """Cleans the OCR text of every data cell (rows 4+) according to its column."""
    for (i, j), val in list(cell_to_text.items()):
        if not val or i < 4:
            continue
        if j == 0:
            # time column
            cell_to_text[(i, j)] = proper_time_format(val)
        elif j == 2 and cell_to_text[(3, 2)] != "watt":
            # split column
            cell_to_text[(i, j)] = proper_time_format(val)
        elif j == 3:
            # stroke rate: digits only
            cell_to_text[(i, j)] = ''.join(c for c in val if c.isdigit())
        else:
            cell_to_text[(i, j)] = ''.join(c for c in val if c.isdigit() or c in [':', '.', 'r'])


def build_csv(cell_to_text):
    """Assembles the CSV string: workout/date comment lines, column header, then data rows."""
    workout = cell_to_text[(1, 0)]
    date = cell_to_text[(2, 0)]
    output = (f"# workout,{workout}\n# date,{date}\n\n"
              f"{cell_to_text[(3, 0)]},{cell_to_text[(3, 1)]},{cell_to_text[(3, 2)]},{cell_to_text[(3, 3)]}\n")

    def data_row(i):
        return f"{cell_to_text[(i, 0)]},{cell_to_text[(i, 1)]},{cell_to_text[(i, 2)]},{cell_to_text[(i, 3)]}\n"

    # How many rows to expect, worked out from the workout description
    try:
        num_rows, rest_row = num_rows_in_table(workout, cell_to_text)
    except Exception:
        num_rows = None
        rest_row = None

    if num_rows is not None:
        stop_num = min(4 + num_rows + 1, 13)
        for i in range(4, stop_num):
            output += data_row(i)
        if rest_row:
            output += f",{cell_to_text[(stop_num, 1)]},,\n"
    else:
        # unknown row count: keep reading rows until a completely empty one
        i = 4
        while any(cell_to_text.get((i, j), "") for j in range(4)):
            output += data_row(i)
            i += 1

    return output


def preform_ocr_table(warped, ocr, conf=0.5):
    """OCRs the table in the warped screen image and returns it as a CSV string."""
    horizontal, vertical = create_table(warped)
    cell_to_text = read_cells(warped, ocr, horizontal, vertical, conf)
    set_column_headers(cell_to_text)
    clean_data_cells(cell_to_text)
    cell_to_text[(2, 0)] = normalize_date(cell_to_text[(2, 0)])
    return build_csv(cell_to_text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=os.path.join(HERE, "images"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--device", default="gpu:0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model = YOLO(os.path.join(HERE, "best.pt"))
    # could not find finetuned model weights, need to retrain
    ocr = TextRecognition(model_name="PP-OCRv5_server_rec", device=args.device)

    for img_path in sorted(glob.glob(os.path.join(args.images, "*.*"))):
        name = os.path.splitext(os.path.basename(img_path))[0]
        try:
            _, warped = screen_finder(img_path, model)
            output = preform_ocr_table(warped, ocr)
        except Exception as e:
            output = f"ERROR: {type(e).__name__}: {e}"

        with open(os.path.join(args.out, name + ".csv"), "w", encoding="utf-8") as f:
            f.write(output)
        print("=====", name)
        print(output)


if __name__ == "__main__":
    main()
