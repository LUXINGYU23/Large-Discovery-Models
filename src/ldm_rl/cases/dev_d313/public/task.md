# Wind farm layout

Maximize annual energy production (MWh/year) for IEA Wind Task 37 Case Study 1 using the
simplified Bastankhah Gaussian wake model and 16-direction wind rose. Place 36 reference turbines,
each with diameter 130 m, inside a circular site of radius 2000 m. The public baseline and site
configuration are available in `public/`.

Submit a JSON object with the sole key `turbines`, containing a 36-by-2 array of finite `[x, y]`
positions in meters. Each position must be at most 2000.01 m from the center; every pair must be
separated by at least 259.9999 m.
