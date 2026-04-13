import cv2
import numpy as np

# Function to detect edges
def detect_edges(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    return edges

# Region of Interest (ROI)
def region_of_interest(image):
    height, width = image.shape
    mask = np.zeros_like(image)

    polygon = np.array([[
        (100, height),
        (width - 100, height),
        (width // 2, int(height * 0.6))
    ]], np.int32)

    cv2.fillPoly(mask, polygon, 255)
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image

# Detect lines using Hough Transform
def detect_lines(image):
    lines = cv2.HoughLinesP(
        image,
        rho=2,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=50,
        maxLineGap=50
    )
    return lines

# Draw lane lines
def draw_lines(image, lines):
    line_image = np.zeros_like(image)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 5)

    return line_image

# Main lane detection function
def lane_detection(frame):
    edges = detect_edges(frame)
    roi = region_of_interest(edges)
    lines = detect_lines(roi)
    line_image = draw_lines(frame, lines)

    final_image = cv2.addWeighted(frame, 0.8, line_image, 1, 1)
    return final_image

# Read video
cap = cv2.VideoCapture("road.mp4")

# Check if video opened successfully
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    output = lane_detection(frame)
    cv2.imshow("Lane Detection", output)

    # Press 'q' to exit
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
