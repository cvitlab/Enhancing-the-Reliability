import os
import glob
import cv2
import numpy as np

image_dir       = "change the image directory"
label_dir       = "change the label directory"          
out_dir_feat1   = "change the output 1 directory"     
out_dir_feat2   = "change the output 2 directory"          
os.makedirs(out_dir_feat1, exist_ok=True)
os.makedirs(out_dir_feat2, exist_ok=True)

image_paths = glob.glob(os.path.join(image_dir, "*.jpg")) + \
              glob.glob(os.path.join(image_dir, "*.png"))

for img_path in image_paths:
    fname    = os.path.basename(img_path)
    name, ext = os.path.splitext(fname)
    label_path = os.path.join(label_dir, name + ".txt")
    if not os.path.isfile(label_path):
        continue


    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    feat1 = img.copy()
    feat2 = np.zeros_like(img)

    with open(label_path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]

    for line in lines:
        cls, x_c, y_c, bw, bh = line.split()
        cls = int(cls)

        if cls not in (1,2):
            continue
        x_c, y_c, bw, bh = map(float, (x_c, y_c, bw, bh))

        x_center = x_c * w
        y_center = y_c * h
        box_w    = bw    * w
        box_h    = bh    * h
        x1 = int(x_center - box_w/2)
        y1 = int(y_center - box_h/2)
        x2 = int(x_center + box_w/2)
        y2 = int(y_center + box_h/2)

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        crop = img[y1:y2, x1:x2].copy()
        ch, cw = crop.shape[:2]

        feat2[y1:y2, x1:x2] = crop


        if cls == 1:
            nx1, ny1 = w - cw, 0       
        else:  
            nx1, ny1 = 0, 0            

        feat1[ny1:ny1+ch, nx1:nx1+cw] = crop

        feat1[y1:y2, x1:x2] = 0

    cv2.imwrite(os.path.join(out_dir_feat1, fname), feat1)
    cv2.imwrite(os.path.join(out_dir_feat2, fname), feat2)

print("Done.")
