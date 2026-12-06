# Shape preview timing in the app (M10)

How long after pressing Generate the user first sees a shape (the rough `preview` event) and the full
shape (generate's `stage_done`). GTX 1070, 2026-12-06, retopo v4 / export v12 (cf1bc6a).

| case | photos | model | preview s | full shape s | generate stage s | first event s |
|-|-|-|-|-|-|-|
| B cold: Generate right after the app started | 4 (lantern) | hy-mv | 96.6 | 124.9 | 75.2 | 41.4 |
| B warm: model already loaded | 4 (ukulele) | hy-mv | 56.6 | 83.1 | 70.2 | 9.1 |
| A switch: Generate right after a 1-photo upload | 1 (lantern) | hy-mini | 33.9 | 46.1 | 36.2 | 8.9 |
| A warm: model already loaded | 1 (ukulele) | hy-mini | 25.1 | 35.9 | 32.0 | 3.1 |

Seconds are wall clock from the POST /run to the event arriving on the events stream.
"First event" is the run's first event (job_start): before it, the run waits for the worker,
which on a cold start is still loading the multi-view model.

* Photos (2-4): about 57 s to the first shape and 83 s to the full shape once the model is loaded.
  Right after the app starts it is 97 s and 125 s; about 40 s of that is the model load.
* One photo: 25-34 s to the first shape, 36-46 s to the full shape. Switching from the multi-view model
  to the one-photo model (the upload starts the load) cost about 10 s.
* The rough preview comes 11-28 s before the full shape.

How it was measured (`preview_timing.json` has the raw numbers):
* `i23d app --no-browser` with a fresh, empty `I23D_HOME`, so nothing came from the cache, at normal priority.
* The script made the same calls as the UI: create the project with the images, set the size from the
  bulk set's `size_hint`, POST `/run`, then read `/events`. It ran with `stop_after: generate`; the later
  stages don't change these two times.

Unverified: I didn't click Generate in the browser, so time for the browser to receive the event and
draw the shape is not included. Each case ran once; the warm cases use a different object from the cold
ones, so the gap mixes model load with the object (lantern gave 401k raw triangles, ukulele 188k).
