import cv2

def preprocess_image(img):
    """
    Takes an image array (RGB) and preprocesses it
    """
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    lab = cv2.cvtColor(blurred, cv2.COLOR_RGB2LAB)

    return lab