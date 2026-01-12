# Image Aliginment using the OpenCv 
 - OpenCv with powerfull and usefull algos helps to algin images as per tamplate 
 - using the orb object spacifiing the number of features to detect in images
 - and then detect those feature and compute
 - it give keypoints , that points corresponds to imges and template
 - with dicriptors
 - after having keypoints and dicrriptors we have to compare
 - and match thenm
 - after matching them 10% of low distance points
 - having homgpy point
 - use wrap the percpective to algin the image 


---
---
---

# IMAGE ALIGNMENT / REGISTRATION 
Image alignment in OpenCV works by identifying common features in two images and using those matches to calculate a transformation matrix (often a homography), which is then applied to warp one image into alignment with the other. This process is robust to changes in perspective, rotation, and scale


## How Image Alignment Works
The process typically involves the following key steps:

   - ### __Feature Detection:__   
      Stable and unique points, called keypoints, are detected in both the reference image and the image to be aligned. Along with their locations, descriptors are computed, which are numerical representations of the region around each keypoint. Popular algorithms in OpenCV include ORB (Oriented FAST and Rotated BRIEF), which is fast and license-free, and SIFT or SURF (though these are patented).
   - ### __Feature Matching:__    
     The descriptors from the two images are compared to find corresponding keypoints (matches) between them. A brute-force matcher (e.g., cv2.BFMatcher or cv2.DescriptorMatcher_create(cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING)) is often used, and matches are sorted by distance (similarity).
   - ### __Homography Computation:__ 
     Using the coordinates of the best matched keypoints, a 3x3 homography matrix is calculated using the cv2.findHomography function. This function often employs the RANSAC (Random Sample Consensus) algorithm to filter out incorrect matches (outliers) and find a robust transformation.
   - ### __Image Warping:__
     The calculated homography matrix is then applied to the image that needs alignment using the cv2.warpPerspective function, effectively transforming its perspective to match the reference image

## Example Code 
This example uses the ORB feature detector and the Brute-Force matcher to align a scanned document image to a template image. 

```python

import cv2
import numpy as np

def align_images(image, template, max_features=500, keep_percent=0.15):
    # Convert images to grayscale
    img1_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

    # Detect keypoints and compute descriptors using ORB
    orb = cv2.ORB_create(nfeatures=max_features)
    keypoints1, descriptors1 = orb.detectAndCompute(img1_gray, None)
    keypoints2, descriptors2 = orb.detectAndCompute(img2_gray, None)

    # Match features
    matcher = cv2.DescriptorMatcher_create(cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING)
    matches = matcher.match(descriptors1, descriptors2, None)

    # Sort matches by score and keep a percentage of the best matches
    matches = sorted(matches, key=lambda x: x.distance)
    numGoodMatches = int(len(matches) * keep_percent)
    matches = matches[:numGoodMatches]

    # Extract location of good matches
    points1 = np.zeros((len(matches), 2), dtype=np.float32)
    points2 = np.zeros((len(matches), 2), dtype=np.float32)

    for i, match in enumerate(matches):
        points1[i, :] = keypoints1[match.queryIdx].pt
        points2[i, :] = keypoints2[match.trainIdx].pt

    # Find homography matrix
    # cv2.RANSAC is used to handle outliers
    h, mask = cv2.findHomography(points1, points2, cv2.RANSAC, 5.0)

    # Use homography to warp the image
    height, width, channels = template.shape
    aligned_image = cv2.warpPerspective(image, h, (width, height))
    
    return aligned_image, h

# Example Usage:
# Load your two images, 'image_to_align.jpg' and 'template_image.jpg'
# img_to_align = cv2.imread('image_to_align.jpg')
# template_img = cv2.imread('template_image.jpg')

# aligned_img, h_matrix = align_images(img_to_align, template_img)

# Display or save the results
# cv2.imshow("Aligned Image", aligned_img)
# cv2.waitKey(0)


```
# Template image 
 - According to which our un-align image will align
 ---




![Template](./scans/form.jpg)

---


# Scan image 

- we want to align it 

![scan image ](./scans/scanned-form.jpg)

---
---

# Keypoints we found 
---
---

- final output image

![Aligned image ](./outputImage.png)

---
---
