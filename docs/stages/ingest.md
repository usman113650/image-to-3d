# Stage: ingest

**What.** Checks the 1 to 4 input images, fixes the photo orientation (EXIF), and names each view
front, right, back or left.

**Why.** The multi-view model needs to know which camera each image came from. Names come from the file
names (`00_front.png`, `chair-left.jpg`, and so on). If no file name says, the images are taken in name
order and a warning is given. A mix of named and unnamed files is an error, because guessing could swap
two views without anyone noticing. A single image is the front.

**Current number.** None yet. It warns below 512 px on the short side.
