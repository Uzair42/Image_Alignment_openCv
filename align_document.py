from py_image_search.aligment_image.align_image import align_images_function

import numpy as np
import cv2 as cv
import imutils
import argparse


# Construct argument parser and pasrs the arguments

ap= argparse.ArgumentParser()

ap.add_argument("-i","--image",required=True, help= " scan image to be align wrt template image")
ap.add_argument("-t","--template",required=True,help="template image according to which input image align")

args=vars(ap.parse_args())


# load the input image and template from disk
print("[INFO] loading images...")
image = cv.imread(args["image"])
template = cv.imread(args["template"])



# align the images
print("[INFO] aligning images...")
aligned = align_images_function(image, template, debug=True)



# resize both the aligned and template images so we can easily
# visualize them on our screen
aligned = imutils.resize(aligned, width=700)
template = imutils.resize(template, width=700)
# our first output visualization of the image alignment will be a
# side-by-side comparison of the output aligned image and the
# template
stacked = np.hstack([aligned, template])


# our second image alignment visualization will be *overlaying* the
# aligned image on the template, that way we can obtain an idea of
# how good our image alignment is
overlay = template.copy()
output = aligned.copy()
cv.addWeighted(overlay, 0.5, output, 0.5, 0, output)
# show the two output image alignment visualizations
cv.imshow("Image Alignment Stacked", stacked)
cv.imshow("Image Alignment Overlay", output)
cv.imwrite("outputImage.png",output)
cv.waitKey(0)


