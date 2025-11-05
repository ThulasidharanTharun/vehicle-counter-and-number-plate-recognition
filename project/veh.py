
# import cv2
# import numpy as np

# # --- Path to your video file ---
# video_path = "video.mp4"

# # --- Load the video ---
# cap = cv2.VideoCapture(video_path)

# # --- Background subtractor (for motion detection) ---
# object_detector = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40)

# # --- Define counting line position ---
# count_line_position = 450
# min_contour_width = 35
# min_contour_height = 35

# # --- Initialize count ---
# vehicle_count = 0

# # --- Store detected vehicles ---
# detect = []
# offset = 6  # allowable error for line crossing

# def center_handle(x, y, w, h):
#     """Return the center coordinates of a bounding box"""
#     x1 = int(w / 2)
#     y1 = int(h / 2)
#     cx = x + x1
#     cy = y + y1
#     return cx, cy

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     # Resize frame for consistency
#     frame = cv2.resize(frame, (1020, 600))

#     # Apply background subtraction
#     mask = object_detector.apply(frame)
#     _, mask = cv2.threshold(mask, 254, 255, cv2.THRESH_BINARY)
#     mask = cv2.dilate(mask, np.ones((5,5)))
#     mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5)))

#     # Find contours
#     contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

#     # Draw counting line
#     cv2.line(frame, (25, count_line_position), (1000, count_line_position), (255, 0, 255), 2)

#     for (i, c) in enumerate(contours):
#         (x, y, w, h) = cv2.boundingRect(c)
#         validate_contour = (w >= min_contour_width) and (h >= min_contour_height)
#         if not validate_contour:
#             continue

#         # Draw rectangle around detected vehicle
#         cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

#         # Get center point of the vehicle
#         center = center_handle(x, y, w, h)
#         detect.append(center)
#         cv2.circle(frame, center, 4, (0, 0, 255), -1)

#         # Check if the vehicle crossed the line
#         for (cx, cy) in detect:
#             if (count_line_position - offset) < cy < (count_line_position + offset):
#                 vehicle_count += 1
#                 detect.remove((cx, cy))
#                 print("Vehicle Count:", vehicle_count)

#     # Display vehicle count
#     cv2.putText(frame, "VEHICLE COUNT: " + str(vehicle_count), (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

#     # Show video
#     cv2.imshow("Vehicle Detection", frame)

#     key = cv2.waitKey(30)
#     if key == 27:  # ESC to exit
#         break

# cap.release()
# cv2.destroyAllWindows()

import cv2
import numpy as np

# Web camera or video input
cap = cv2.VideoCapture('video.mp4')

min_width_react = 80  # min width rectangle
min_hieght_react = 80  # min height rectangle

count_line_position = 550

# Initialize subtractor
algo = cv2.bgsegm.createBackgroundSubtractorMOG()

def center_handle(x, y, w, h):
    x1 = int(w / 2)
    y1 = int(h / 2)
    cx = x + x1
    cy = y + y1
    return cx, cy

detect = []
offset = 6  # Allowable error between pixels
counter = 0

while True:
    ret, frame1 = cap.read()
    if not ret:
        break

    grey = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(grey, (3, 3), 5)

    # Applying background subtraction
    img_sub = algo.apply(blur)
    dilat = cv2.dilate(img_sub, np.ones((5, 5)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilatada = cv2.morphologyEx(dilat, cv2.MORPH_CLOSE, kernel)
    dilatada = cv2.morphologyEx(dilatada, cv2.MORPH_CLOSE, kernel)
    
    contours, h = cv2.findContours(dilatada, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    cv2.line(frame1, (25, count_line_position), (1200, count_line_position), (255, 127, 0), 3)

    for (i, c) in enumerate(contours):
        (x, y, w, h) = cv2.boundingRect(c)
        validate_counter = (w >= min_width_react) and (h >= min_hieght_react)
        if not validate_counter:
            continue
        
        cv2.rectangle(frame1, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame1, "VEHICLE COUNTER :" + str(counter), (x, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 244, 0), 2)

        center = center_handle(x, y, w, h)
        detect.append(center)
        cv2.circle(frame1, center, 4, (0, 0, 255), -1)

    for (x, y) in detect:
        if (count_line_position - offset) < y < (count_line_position + offset):
            counter += 1
            cv2.line(frame1, (25, count_line_position), (1200, count_line_position), (0, 127, 255), 3)
            detect.remove((x, y))
            print("Vehicle Counter:" + str(counter))

    cv2.putText(frame1, "VEHICLE COUNTER :" + str(counter), (450, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)

    cv2.imshow('Video Original', frame1)

    if cv2.waitKey(1) == 13:  # Enter key to break
        break

cv2.destroyAllWindows()
cap.release()