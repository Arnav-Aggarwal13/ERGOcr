"""Erg screen OCR: YOLO screen detection -> perspective warp -> PaddleOCR table reading.
Extracted from the Colab notebook (summer_erg_screen_ocr.py). Usage:
    python run_ocr.py [--images images] [--out results] [--device gpu:0]
"""
import argparse, glob, os, re
from datetime import timedelta
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import pandas as pd
from ultralytics import YOLO
from paddleocr import TextRecognition

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_SIZE = 640
model = YOLO(os.path.join(HERE, "best.pt"))   # used as a global by screen_finder()

# ---- functions copied unchanged from the notebook ----
def find_min_sum_row(gray_image, start_row, end_row, window_size):
  """
  Iterates through a given range of rows in a grayscale image,
  calculates the sum of pixel values for a sliding window of rows,
  and returns the middle row of the window with the smallest sum.

  Args:
    gray_image: A NumPy array representing the grayscale image.
    start_row: The starting row index for the iteration.
    end_row: The ending row index for the iteration.
    window_size: The size of the sliding window (must be odd).

  Returns:
    The index of the middle row of the window with the smallest sum.
    Returns -1 if input is invalid or no rows are found within the range.
  """
  if window_size % 2 == 0 or window_size < 1:
    print("Error: window_size must be an odd positive integer.")
    return -1

  if not isinstance(gray_image, np.ndarray) or len(gray_image.shape) != 2 :
      print("Error: Invalid image input. Please provide a 2D grayscale image as a NumPy array.")
      return -1

  min_sum = float('inf')
  min_row = -1

  for i in range(start_row, end_row - window_size + 2):
    window_sum = 0
    for j in range(window_size):
      if i + j < gray_image.shape[0]:  # Check if the row index is within image bounds
          window_sum += np.sum(gray_image[i + j])
      else:
          print("Row index out of bounds")
          return -1  # Or handle this error differently


    if window_sum < min_sum:
      min_sum = window_sum
      min_row = i + window_size // 2

  return min_row

def find_max_sum_col(gray_image, start_col, end_col, window_size, row_bound=None):
    """
    Iterates through columns of a grayscale image, finds the column with the maximum sum within a sliding window,
    optionally bounded by rows.

    Args:
        gray_image: Grayscale image as a NumPy array.
        start_col: Starting column index.
        end_col: Ending column index.
        window_size: Size of the sliding window (must be odd).
        row_bound: Optional tuple (min_row, max_row) to restrict the row range.

    Returns:
        Index of the middle column of the window with the maximum sum, or -1 on error.
    """
    if window_size % 2 == 0 or window_size < 1:
        print("Error: window_size must be an odd positive integer.")
        return -1

    if not isinstance(gray_image, np.ndarray) or len(gray_image.shape) != 2:
        print("Error: Invalid image input.")
        return -1

    max_sum = float('-inf')
    max_col = -1

    min_row = 0
    max_row = gray_image.shape[0]

    if row_bound:
        min_row, max_row = row_bound
        if not (0 <= min_row < max_row <= gray_image.shape[0]):
            print("Error: Invalid row bounds.")
            return -1

    for i in range(start_col, end_col - window_size + 2):
        window_sum = 0
        for j in range(window_size):
            if 0 <= i + j < gray_image.shape[1]:
                window_sum += np.sum(gray_image[min_row:max_row, i+j])
            else:
                print("Column index out of bounds")
                return -1

        if window_sum > max_sum:
            max_sum = window_sum
            max_col = i + window_size // 2

    return max_col
def find_max_sum_row(gray_image, start_row, end_row, window_size):
    """
    Iterates through a given range of rows in a grayscale image,
    calculates the sum of pixel values for a sliding window of rows,
    and returns the middle row of the window with the largest sum.

    Args:
      gray_image: A NumPy array representing the grayscale image.
      start_row: The starting row index for the iteration.
      end_row: The ending row index for the iteration.
      window_size: The size of the sliding window (must be odd).

    Returns:
      The index of the middle row of the window with the largest sum.
      Returns -1 if input is invalid or no rows are found within the range.
    """
    #Error handling
    if window_size % 2 == 0 or window_size < 1:
      print("Error: window_size must be an odd positive integer.")
      return -1

    if not isinstance(gray_image, np.ndarray) or len(gray_image.shape) != 2 :
        print("Error: Invalid image input. Please provide a 2D grayscale image as a NumPy array.")
        return -1

    max_sum = float('-inf') #Initialize with negative infinity
    max_row = -1

    for i in range(start_row, end_row - window_size + 2):
      window_sum = 0
      for j in range(window_size):
        if i + j < gray_image.shape[0]:  # Check if the row index is within image bounds
            window_sum += np.sum(gray_image[i + j])
        else:
            print("Row index out of bounds")
            return -1  # Or handle this error differently

      if window_sum > max_sum: #Find maximum sum
        max_sum = window_sum
        max_row = i + window_size // 2

    return max_row


def proper_time_format(time_str):
    # Strip everything except digits, colons, and periods
    if time_str and time_str[0] == 'r':
        return time_str #can make new function to do this properly
    clean = ''.join(c for c in time_str if c.isdigit() or c in [':', '.', 'r'])
    digits = ''.join(filter(str.isdigit, clean))

    if len(digits) < 2:
        print('incorrect num digits:', digits)

        return clean

    # last digit is tenths
    decimal_part = '.' + digits[-1]
    pre_decimal_digits = digits[:-1]

    # split into 2-digit blocks from right
    parts = []
    i = len(pre_decimal_digits)
    while i > 0:
        if i >= 2:
            parts.insert(0, pre_decimal_digits[i-2:i])
            i -= 2
        else:
            parts.insert(0, pre_decimal_digits[:i])
            i = 0

    # if there's only one block, that's seconds — insert empty minutes
    if len(parts) == 1:
        parts.insert(0, ':')

    formatted = ':'.join(parts) + decimal_part

    # collapse any accidental double-colons
    while '::' in formatted:
        formatted = formatted.replace('::', ':')

    return formatted

MONTHS = {
    'Jan','Feb','Mar','Apr','May','Jun',
    'Jul','Aug','Sep','Oct','Nov','Dec'
}

def normalize_date(date_str):
    # Remove every space/tab/etc.
    compact = re.sub(r'[^A-Za-z0-9]', '', date_str)

    # Try to match exactly: 3 letters then 2 digits (day) then 4 digits (year)
    m = re.fullmatch(r'([A-Za-z]{3})(\d{2})(\d{4})', compact)
    if not m:
        # didn’t even fit the basic pattern → give up
        return date_str

    mon, day_s, year = m.groups()
    mon = mon.title()  # e.g. “nov” → “Nov”

    if mon not in MONTHS:
        # not one of the 12 → give up
        return date_str

    # Remove any leading zero in the day (“08” → “8”), but keep “10”+ intact

    return f"{mon} {day_s} {year}"

def get_row_transitions(image_input, min_transition_threshold=1):
    """
    Analyze an image for black-white transitions in each row.

    Parameters:
    - image_input: File path or NumPy array (BGR or grayscale).
    - min_transition_threshold: Minimum number of transitions to count a row as 'active'.

    Returns:
    - transitions: list of transition counts per row
    - avg_all_rows: average transitions across all rows
    - avg_active_rows: average transitions in rows with at least `min_transition_threshold`
    - active_row_count: number of rows with transitions ≥ threshold
    """
    # Load image if path is given
    if isinstance(image_input, str):
        image = cv2.imread(image_input, cv2.IMREAD_GRAYSCALE)
    else:
        image = image_input.copy()
        if len(image.shape) == 3:  # Convert to grayscale if needed
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Binarize image using Otsu's method
    _, binary = cv2.threshold(image, 100, 255, cv2.THRESH_BINARY)

    transitions = []
    for row in binary:
        diff = np.diff(row)
        num_transitions = np.count_nonzero(diff)
        transitions.append(num_transitions)

    # Filter active rows
    active_transitions = [t for t in transitions if t >= min_transition_threshold]

    avg_all_rows = np.mean(transitions)
    avg_active_rows = np.mean(active_transitions) if active_transitions else 0
    active_row_count = len(active_transitions)

    return {
        'transitions': transitions,
        'avg_all_rows': avg_all_rows,
        'avg_active_rows': avg_active_rows,
        'active_row_count': active_row_count,
        'num_rows': len(transitions)
    }

def get_column_transitions(image_input, min_transition_threshold=1):
    """
    Analyze an image for black-white transitions in each column.

    Parameters:
    - image_input: File path or NumPy array (BGR or grayscale).
    - min_transition_threshold: Minimum number of transitions to count a column as 'active'.

    Returns:
    - transitions: list of transition counts per column
    - avg_all_columns: average transitions across all columns
    - avg_active_columns: average transitions in columns with at least `min_transition_threshold`
    - active_column_count: number of columns with transitions ≥ threshold
    """
    # Load image if path is given
    if isinstance(image_input, str):
        image = cv2.imread(image_input, cv2.IMREAD_GRAYSCALE)
    else:
        image = image_input.copy()
        if len(image.shape) == 3:  # Convert to grayscale if needed
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Binarize image using Otsu's method
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    plt.imshow(binary)
    plt.axis('off')
    plt.show()
    transitions = []
    for col in binary.T:  # Transpose image to iterate over columns
        diff = np.diff(col)
        num_transitions = np.count_nonzero(diff)
        transitions.append(num_transitions)

    # Filter active columns
    active_transitions = [t for t in transitions if t >= min_transition_threshold]

    avg_all_columns = np.mean(transitions)
    avg_active_columns = np.mean(active_transitions) if active_transitions else 0
    active_column_count = len(active_transitions)

    return {
        'transitions': transitions,
        'avg_all_columns': avg_all_columns,
        'avg_active_columns': avg_active_columns,
        'active_column_count': active_column_count,
        'num_columns': len(transitions)
    }
def parse_time_string(s):
    """Parses time strings in h:mm:ss.ms, mm:ss.ms, :ss.ms, or ss.ms format into timedelta."""
    s = s.strip().lstrip(':')  # Remove leading/trailing whitespace and colon
    parts = s.split(':')

    if len(parts) == 3:
        h, m, sec = parts
        return timedelta(hours=int(h), minutes=int(m), seconds=float(sec))
    elif len(parts) == 2:
        m, sec = parts
        return timedelta(minutes=int(m), seconds=float(sec))
    elif len(parts) == 1:
        sec = parts[0]
        return timedelta(seconds=float(sec))
    else:
        raise ValueError(f"Invalid time format: {s}")
def num_rows_in_table(workout_type, cell_to_text):
  if 'v' in workout_type:
    # vertical workout
    return (None, None)
  elif 'x' in workout_type:
    # interval workout
    workout_split = workout_type.split('x')
    if int(workout_split[0]) >= 8:
      return (None, None)
    return (int(workout_split[0]), 1)
  elif 'm' in workout_type:
    # time workout
    workout_split = workout_type.split('m')
    total_meters = int(cell_to_text[(4,1)])
    if cell_to_text[(6,1)] == '':
      return (total_meters // int(cell_to_text[(5,1)]), 0) #wont work for extreme case of wokout split, where split is geater than half of total_meters
    else:
      meter_split = int(cell_to_text[(6,1)]) - int(cell_to_text[(5,1)])
      return (total_meters // meter_split, 0)
  elif ':' in workout_type:
    # time workout
    total_time = parse_time_string(cell_to_text[(4,0)])
    print(total_time)
    time_split = parse_time_string(cell_to_text[(5,0)])
    print(time_split)
    if cell_to_text[(6,0)] == '':
      return (total_time // time_split, 0)
    time_split = parse_time_string(cell_to_text[(6,0)]) - time_split
    num_rows = total_time // time_split
    if total_time % time_split != timedelta(0,0):
      num_rows += 1
    return (num_rows, 0)
  else:
    return (None, None)

def split_to_seconds(s):
    minutes, rest = s.split(":")
    return int(minutes) * 60 + float(rest)

# Convert back -> "M:SS.s" format
def seconds_to_split(t):
    minutes = int(t // 60)
    seconds = t % 60
    return f"{minutes}:{seconds:04.1f}"

"""#Core Functions"""

# 3. Inference + cropping loop
def screen_finder(img_path, epsilon=75, debug=False):
  #####Loads image then finds bounding box around screen####
  img = cv2.imread(img_path)
  orig_img = cv2.imread(img_path)
  im_copy = img.copy()
  results = model.predict(source=img, conf=0.25, imgsz=IMG_SIZE, verbose=False)
  boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)  # shape: (N,4)
  best_box = boxes[0]
  x1, y1, x2, y2 = best_box
  cv2.rectangle(im_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
  # Adds a litte space around image to fully capture edges of screen
  x1_pad = max(0, x1 - epsilon)
  y1_pad = max(0, y1 - epsilon)
  x2_pad = min(img.shape[1], x2 + epsilon)
  y2_pad = min(img.shape[0], y2 + epsilon)
  crop = img[y1_pad:y2_pad, x1_pad:x2_pad]
  # orig_crop = orig_img[int(y1_pad / scale) :int(y2_pad / scale), int(x1_pad / scale):int(x2_pad/scale)]
  crop_copy = crop.copy()
  crop_copy_2 = crop.copy()
  # plt.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
  # plt.axis('off')
  # plt.show()
  gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
  blurred = cv2.GaussianBlur(gray, (41, 41), 0)

  grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
  grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
  grad_magnitude = cv2.magnitude(grad_x, grad_y)
  grad_magnitude = cv2.convertScaleAbs(grad_magnitude)
  _, edges = cv2.threshold(grad_magnitude,4,255,cv2.THRESH_BINARY)
  if debug:
    plt.imshow(cv2.cvtColor(edges, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()


  contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  cv2.drawContours(crop_copy, contours, -1, (0, 255, 0), 1)
  h, w = crop.shape[:2]
  crop_area = h * w
  # Filter contours based on area
  points = []
  for cnt in contours:
    peri = cv2.arcLength(cnt, True)
    # approx = cv2.approxPolyDP(cnt, 0.01 * peri, False)
    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)

    if hull_area > 0.3 * crop_area:
      cv2.drawContours(crop_copy_2, [hull], -1, (0, 0, 255), 2)
      for point in hull:
        p = np.array(point[0])
        points.append(point[0])
  # Find the four corners of the screen
  if debug:
    plt.imshow(cv2.cvtColor(crop_copy_2, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()
  top_left_corner = np.array([0, 0])
  top_right_corner = np.array([w, 0])
  bottom_left_corner = np.array([0, h])
  bottom_right_corner = np.array([w, h])

  points_array = np.array(points)
  # Of the points in the contours, grab the one closest to each corner
  # The closets points to the corners are the screen corners
  try:
    closest_to_top_left = points_array[np.argmin(np.linalg.norm(points_array - top_left_corner, axis=1))]
    closest_to_top_right = points_array[np.argmin(np.linalg.norm(points_array - top_right_corner, axis=1))]
    closest_to_bottom_left = points_array[np.argmin(np.linalg.norm(points_array - bottom_left_corner, axis=1))]
    closest_to_bottom_right = points_array[np.argmin(np.linalg.norm(points_array - bottom_right_corner, axis=1))]
  except:
    print("ERROR: screen not found")
    return crop, crop
  # if debug:
  #   cv2.circle(crop_copy, tuple(closest_to_top_left), 5, (0, 0, 255), -1)
  #   cv2.circle(crop_copy, tuple(closest_to_top_right), 5, (0, 0, 255), -1)
  #   cv2.circle(crop_copy, tuple(closest_to_bottom_left), 5, (0, 0, 255), -1)
  #   cv2.circle(crop_copy, tuple(closest_to_bottom_right), 5, (0, 0, 255), -1)
  #   plt.imshow(cv2.cvtColor(crop_copy, cv2.COLOR_BGR2RGB))
  #   plt.axis('off')
  #   plt.show()

  src = np.array([closest_to_top_left, closest_to_top_right, closest_to_bottom_right, closest_to_bottom_left], dtype="float32")
  w1 = np.linalg.norm(closest_to_top_right - closest_to_top_left)
  w2 = np.linalg.norm(closest_to_bottom_right - closest_to_bottom_left)
  h1 = np.linalg.norm(closest_to_bottom_left - closest_to_top_left)
  h2 = np.linalg.norm(closest_to_bottom_right - closest_to_top_right)
  side = int(np.round(max(w1, w2, h1, h2)))

  # build destination coords for a perfect square
  dst = np.array([
      [0,      0     ],  # top-left
      [side-1, 0     ],  # top-right
      [side-1, side-1],  # bottom-right
      [0,      side-1]   # bottom-left
  ], dtype="float32")

  #compute and apply the perspective transform
  M      = cv2.getPerspectiveTransform(src, dst)
  warped = cv2.warpPerspective(crop, M, (side, side))
  return crop, warped


def create_table(warped):
  warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
  h, w = warped.shape[:2]
  blurred = cv2.GaussianBlur(warped_gray, (5,5), 3)
  grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
  grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
  grad_magnitude = cv2.magnitude(grad_x, grad_y)
  grad_magnitude = grad_magnitude.astype(np.uint8)
  grad_magnitude = cv2.GaussianBlur(grad_magnitude, (5,5), 0)
  thresh = cv2.adaptiveThreshold(
                                grad_magnitude,
                                255,
                                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY,
                                3,
                                0
                            )
  edges = thresh.astype(np.uint8)
  avg_axis = (h+w)/2
  rel_min_line_len = avg_axis/2.5
  rel_max_line_gap = avg_axis/8
  lines = cv2.HoughLinesP(edges,
                          rho=1,
                          theta=np.pi/180,
                          threshold=25,
                          minLineLength=150,
                          maxLineGap=7)

  horizontals = []
  verticals   = []
  angle_thresh = 25
  if lines is not None:
      for x1,y1,x2,y2 in lines[:,0]:
          theta = np.degrees(np.arctan2((y2-y1),(x2-x1)))
          if abs(theta) < angle_thresh or abs(abs(theta)-180) < angle_thresh:
              horizontals.append((x1,y1,x2,y2))
          elif abs(abs(theta)-90) < angle_thresh:
              verticals.append((x1,y1,x2,y2))


  keep_hor = []
  init_y = 0
  est = int(0.3956043956043956 * h)
  delta = int(0.06593406593406594 * h)
  for x1,y1,x2,y2 in horizontals:
    y = (y1+y2)/2
    if y > est-40 and y < est+40:
      keep_hor.append((x1,y1,x2,y2))
      init_y +=y
  try:
    init_y = int(init_y/len(keep_hor))
  except:
    init_y = est
    print('no hor found')

  flag = True
  certain_y = find_min_sum_row(warped_gray, init_y-7, init_y+7, 3)
  upper = certain_y - int(0.08058608058608059 * h)
  upper_hor = [(0,upper), (w, upper)]
  vert1 = w* 0.326996336996337
  vert2 = w*0.5138095238095238
  vert3 = w*0.7042857142857143
  vert4 = w*0.7984249084249084
  date_col_name = certain_y - int(0.15384615384615385 * h)
  workout_date = certain_y - int(0.21978021978021978*h)
  vert1 = find_max_sum_col(warped_gray, int(vert1)-40, int(vert1)+40, 39, (upper, h))
  vert2 = find_max_sum_col(warped_gray, int(vert2)-40, int(vert2)+40, 39, (upper, h))
  vert3 = find_max_sum_col(warped_gray, int(vert3)-40, int(vert3)+40, 39, (upper, h))
  date_col_name_hor = [(0, int(date_col_name)), (w, int(date_col_name))]
  workout_date_hor = [(0, int(workout_date)), (int(vert2) + 40, int(workout_date))]
  certain_y_hor = [(0,certain_y), (w, certain_y)]
  view_detail_workout = certain_y - int(0.30036630036630035 * h)
  view_detail_workout_hor = [(0, int(view_detail_workout)), (w, int(view_detail_workout))]
  hor_lines = [upper_hor, date_col_name_hor, workout_date_hor, certain_y_hor, view_detail_workout_hor]
  certain_y+=delta
  while flag:
    better_y = find_max_sum_row(warped_gray, int(certain_y)-24, int(certain_y)+24, 25)
    if better_y != -1:
      certain_y = better_y
    hor_lines.append([(0,certain_y), (w, certain_y)])
    certain_y+=delta
    if certain_y > h:
      flag = False

  vert_lines = [[(int(vert1),int(date_col_name)), (int(vert1), h)], [(int(vert2),0), (int(vert2), h)], [(int(vert3),int(date_col_name)), (int(vert3), h)], [(int(vert4),int(date_col_name)), (int(vert4), h)]]
  vert0 = int(0.05*w)
  hor_lines.append([(0,0), (0,w)])
  hor_lines.append([(h,0), (h,w)])
  vert_lines.append([(vert0,0), (vert0,h)])
  # vert_lines.append([(0,w), (h,w)])
  horizontal = sorted(set([pt1[1] for pt1, pt2 in hor_lines]))
  vertical = sorted(set([pt1[0] for pt1, pt2 in vert_lines]))
  return horizontal, vertical, hor_lines, vert_lines

def preform_ocr_table(crop_img_bgr, warped, ocr, name='', conf=0.5, det=None, debug=False, hname='No Name'):
  h, w = warped.shape[:2]
  horizontal, vertical, hor_lines, vert_lines = create_table(warped)

  epsilon = 16
  hei, wid = warped.shape[:2]
  cell_to_text = dict()
  cell_img_dict = dict()
  # worst_rec_score = 1
  # worst_rec_text = ""
  cell_score = dict()

  system_msg = {
      "role": "system",
      "content": (
        "You are an OCR assistant for ergometer screens."
      )
    }



  print(vertical)
  for i in range(len(horizontal) - 1):
      for j in range(len(vertical) - 1):
        y1, y2 = horizontal[i], horizontal[i + 1]

        if i == 1 and j == 0:
            x1 = 0
            x2 = vertical[2]
            y1_pad = max(0, y1 - epsilon)
            y2_pad = min(hei, y2 + epsilon)
            x1_pad = max(0, x1 - epsilon)
            x2_pad = min(wid, x2 + epsilon)
            cell_img = warped[y1_pad:y2_pad, x1_pad:x2_pad]

            result = ocr.predict(cell_img)
            text = ""
            for res in result:
              if res['rec_score'] > conf:
                text = res['rec_text']
              # text = str(res['rec_score'])
                cell_score[(i,j)] = (res['rec_score'], text)

                break


        elif i == 1 and j == 1:
            continue
            text = ""

        elif i == 2 and j == 0:
            x1 = 0
            x2 = vertical[2]
            y1_pad = max(0, y1 - epsilon)
            y2_pad = min(hei, y2 + epsilon)
            x1_pad = max(0, x1 - epsilon)
            x2_pad = min(wid, x2 + epsilon)
            cell_img = warped[y1_pad:y2_pad, x1_pad:x2_pad]

            result = ocr.predict(cell_img, )
            text = ""
            for res in result:
              if res['rec_score'] > conf:
                text = res['rec_text']
                cell_score[(i,j)] = (res['rec_score'], text)
                # text = str(res['rec_score'])
                break

        elif i == 2 and j == 1:
            continue
            text = ""



        else:
            x1, x2 = vertical[j], vertical[j + 1]
            y1_pad = max(0, y1 - epsilon)
            y2_pad = min(hei, y2 + epsilon)
            x1_pad = max(0, x1 - epsilon)
            x2_pad = min(wid, x2 + epsilon)

            cell_img = warped[y1_pad:y2_pad, x1_pad:x2_pad]

            text = ""
            # if text_flag:
            cell_img = cv2.GaussianBlur(cell_img, (5,5), 0)
            # latest_conf = 0
            result = ocr.predict(cell_img)
            latest_conf =  conf
            best_conf = 0
            best_text = ""
            for res in result:
              if res['rec_score'] > best_conf:
                best_text = res['rec_text']
                # cell_score[(i,j)] = (res['rec_score'], text)
                best_conf = res['rec_score']
              if res['rec_score'] > latest_conf:
                text = res['rec_text']
                cell_score[(i,j)] = (res['rec_score'], text)
                latest_conf = res['rec_score']

        if debug:
          plt.imshow(cell_img)
          plt.axis('off')
          if text =="":
            plt.title(f"NOT REAL score: {best_conf}, text: {best_text}")
          else:
            plt.title(f"score: {latest_conf}, text: {text}")
          plt.show()
        cell_to_text[(i, j)] = text
        cell_img_dict[(i, j)] = cell_img


  # print(cell_score)
  cell_to_text[(3,0)] = "time"
  cell_to_text[(3,1)] = "meter"
  if "5" in cell_to_text.get((3,2), ""):
    cell_to_text[(3,2)] = "/500m"
    cell_to_text[(3,3)] = "s/m"
  elif "1" in cell_to_text.get((3,2), ""):
    cell_to_text[(3,2)] = "/1000m"
    cell_to_text[(3,3)] = "rpm"
    hname += " (berg)"
  elif "000" in cell_to_text.get((3,2), ""):
    cell_to_text[(3,2)] = "/1000m"
    cell_to_text[(3,3)] = "rpm"
    hname += " (berg)"
  else:
    cell_to_text[(3,2)] = "watt"
    try:
      tester = int(cell_to_text.get((4,3), 0))
    except:
      tester = 0
    if tester > 50:
      cell_to_text[(3,3)] = "rpm"
      hname += " (berg)"
    else:
      cell_to_text[(3,3)] = "s/m"

  for (key, val) in cell_to_text.items():
    i, j = key
    if not val:
      continue
    if i >=4:
      if j == 0:
        #print(val)
        cell_to_text[key] = proper_time_format(val)
      elif j == 2 and cell_to_text[(3,2)] != "watt":
        #print(val)
        cell_to_text[key] = proper_time_format(val)
      elif j == 3:
        #print(val)
        cell_to_text[key] = ''.join(c for c in val if c.isdigit())
      else:
        cell_to_text[key] = ''.join(c for c in val if c.isdigit() or c in [':', '.', 'r'])
  cell_to_text[(2,0)] = normalize_date(cell_to_text[(2,0)])
  output =   f"# workout,{cell_to_text[(1,0)]}\n# date,{cell_to_text[(2,0)]}\n\n{cell_to_text[(3,0)]},{cell_to_text[(3,1)]},{cell_to_text[(3,2)]},{cell_to_text[(3,3)]}\n"
  try:
    num_rows, rest_row = num_rows_in_table(cell_to_text[(1,0)], cell_to_text)
  except:
    num_rows = None
    rest_row = None
  if num_rows != None:
    stop_num = min(4 + num_rows + 1, 13)
    for i in range(4, stop_num):
      output += f"{cell_to_text[(i,0)]},{cell_to_text[(i,1)]},{cell_to_text[(i,2)]},{cell_to_text[(i,3)]}\n"
    if rest_row:
      output += f",{cell_to_text[(stop_num,1)]},,\n"

  else:
    i=4
    while cell_to_text.get((i,0), "") or cell_to_text.get((i,1), "") or cell_to_text.get((i,2), "") or cell_to_text.get((i,3), ""):
      output += f"{cell_to_text[(i,0)]},{cell_to_text[(i,1)]},{cell_to_text[(i,2)]},{cell_to_text[(i,3)]}\n"
      i+=1


#   df = pd.DataFrame({
#     "Name": [hname],
#     # "Split 1": [cell_to_text[(5,2)]],
#     # "Time 1": [cell_to_text[(5, 0)]],
#     # "Split 2": [cell_to_text[(6,2)]],
#     # "Time 2": [cell_to_text[(6, 0)]],
#     # "Split 3": [cell_to_text[(7,2)]],
#     # "Time 3": [cell_to_text[(7, 0)]],
#     # "Split 4": [cell_to_text[(8,2)]],
#     # "Time 4": [cell_to_text[(8, 0)]],
#     # "Split 5": [cell_to_text[(9,2)]],
#     # "Time 5": [cell_to_text[(9, 0)]],
#     "Average Split": [cell_to_text[(4,2)]],
#     # "Total Meters": [cell_to_text[(4,1)]],
#     "Time": [cell_to_text[(4, 0)]],
# })
  # if GLOBAL_RESULTS_DICT.get(hname) is None:
  #   GLOBAL_RESULTS_DICT[hname] = df






  # labels = []
  # for i_a,j in [(1,0), (2,0)]:
  #   plt.imsave(f'/content/drive/MyDrive/6.S058/CV_Final_Project/ocr_finetune/new_im/{name}_{num}.jpg', cell_img_dict[(i_a,j)])
  #   labels.append(f"images/{name}_{num}.jpg {cell_to_text[(i_a,j)]}\n")
  #   num+=1
  # i-=1
  # for j in range(3):
  #   if cell_to_text[i,j]:
  #     plt.imsave(f'/content/drive/MyDrive/6.S058/CV_Final_Project/ocr_finetune/new_im/{name}_{num}.jpg', cell_img_dict[(i,j)])
  #     labels.append(f"images/{name}_{num}.jpg {cell_to_text[(i,j)]}\n")
  #     num+=1
  # i=4

  # while cell_to_text.get((i,0), "") or cell_to_text.get((i,1), "") or cell_to_text.get((i,2), "") or cell_to_text.get((i,3), ""):
  #   for j in range(4):
  #     plt.imsave(f'/content/drive/MyDrive/6.S058/CV_Final_Project/ocr_finetune/images/{name}_{num}.jpg', cell_img_dict[(i,j)])
  #     labels.append(f"images/{name}_{num}.jpg {cell_to_text[(i,j)]}\n")
  #     num+=1
  #   i+=1

  # with open(f'/content/drive/MyDrive/6.S058/CV_Final_Project/ocr_finetune/labels/{name}.txt', 'w', encoding='utf-8') as f:
  #   f.writelines(labels)



  # output_splitted = output.split('\n')

  # last_row = output_splitted.pop(len(output_splitted)-2)

  # last_row_items = last_row.split(',')

  # last_row_count = 0
  # for item in last_row_items:
  #   if item != '':
  #     last_row_count +=1
  # new_last = []
  # if last_row_count < 4:
  #   if last_row_items[0] != '' and last_row_items[1] != '':
  #     rest = last_row_items[0]
  #   else:
  #     rest = last_row_items[1]
  #   if rest == '':
  #     return '\n'.join(output_splitted)
  #   elif rest[0] != 'r':
  #     if rest[0].isdigit():
  #       rest = 'r' + rest
  #     else:
  #       rest = 'r' + rest[1:]
  #   new_last.append('')
  #   new_last.append(rest)
  #   new_last.append('')
  #   new_last.append('')
  #   output_splitted = output_splitted[:-1]
  #   output_splitted.append(','.join(new_last))
  #   output_splitted.append('')
  #   output = '\n'.join(output_splitted)
  # else:
  #   output_splitted = output_splitted[:-1]
  #   output_splitted.append(last_row)
  #   output_splitted.append('')
  #   output = '\n'.join(output_splitted)
  # print('HERE', (worst_rec_score, worst_rec_text))
  # return (output, df)
  return output

"""#DO NOT TOUCH"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=os.path.join(HERE, "images"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--device", default="gpu:0")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # Stock Paddle-released model (fine-tuned weights are unavailable)
    ocr = TextRecognition(model_name="PP-OCRv5_server_rec", device=a.device)
    for p in sorted(glob.glob(os.path.join(a.images, "*.*"))):
        name = os.path.splitext(os.path.basename(p))[0]
        try:
            crop, warped = screen_finder(p)
            output = preform_ocr_table(crop, warped, ocr, name=name)
        except Exception as e:
            output = f"ERROR: {type(e).__name__}: {e}"
        with open(os.path.join(a.out, name + ".csv"), "w", encoding="utf-8") as f:
            f.write(output)
        print("=====", name); print(output)


if __name__ == "__main__":
    main()
