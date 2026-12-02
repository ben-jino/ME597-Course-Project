# data/

Put the IP102 classification images here. This folder is git-ignored apart from this file.

1. Open the IP102 Google Drive link in https://github.com/xpwu95/IP102 and download
   `Classification/ip102_v1.1.tar` (3.03 GB). The `Detection` files are not needed.
2. Extract it into this folder. From the project folder, in Mac Terminal or Windows Command Prompt
   (Windows 10 and 11 include `tar`):
   - If you downloaded the whole Drive folder into `Data/` (so the file is `Data/Classification/ip102_v1.1.tar`):
     `tar -xf Data/Classification/ip102_v1.1.tar -C Data`
   - If the tar is directly in this folder: `tar -xf data/ip102_v1.1.tar -C data`
   - Or double-click the file on a Mac, or use 7-Zip on Windows, and move the result here.
3. You should end up with `data/ip102_v1.1/images/` (75,222 JPEGs) plus `train.txt`, `val.txt`, `test.txt`
   (45,095 / 7,508 / 22,619 lines, labels 0 to 101).
   Run `python scripts/check_data.py` to confirm. A slightly different layout is fine: the code
   searches for `train.txt` and the image files.
4. You can delete the `.tar` files afterwards. The `Detection/` files are only for the detection stretch goal.

Optional: `python scripts/resize_images.py` writes a smaller copy to `data/ip102_256/` that
loads faster during training.
