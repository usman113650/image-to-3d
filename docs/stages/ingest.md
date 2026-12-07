# Stage: ingest

**What.** Checks the 1 to 4 input images, fixes the photo orientation (EXIF), and names each view
front, right, back or left.

**Why.** The multi-view model needs to know which camera each image came from. Names come from the file
names (`00_front.png`, `chair-left.jpg`, and so on). If no file name says, the images are taken in name
order and a warning is given. A mix of named and unnamed files is an error, because guessing could swap
two views without anyone noticing. A single image is the front.

**Current number.** None yet. It warns below 512 px on the short side.

**Fallbacks (R1).** If the stage fails it runs again on its next rung: use what can be read: unreadable images skipped, the first 4 used, views taken in order when the names are unclear, the first image as front. It stops only when no image can be read. A missed gate no longer stops the job; it becomes a quality flag in `quality.md`, with the next rung offered as a retry.
