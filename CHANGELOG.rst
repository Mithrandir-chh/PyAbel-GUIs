Changelog
=========

Unreleased
----------
* PyAbel is no longer copied into this repository. It is installed from its
  official release (0.9.1), automatically, along with the GUI. PyAbel's own
  history is in `its changelog
  <https://github.com/PyAbel/PyAbel/blob/master/CHANGELOG.rst>`__.
* The GUI can be installed with pip and started with ``pyabel-studio``.
* The Nestor–Olsen method is offered only when the installed PyAbel includes
  it. PyAbel 0.9.1 does not. Results of the other ten methods are unchanged.
* The macOS and Windows applications are built with Python 3.12 and the official
  PyAbel package, so building them no longer needs a C compiler.
* Image Generator can export the synthetic distribution as a 3D STL model.
  The generated image is the central slice of a cylindrically symmetric 3D
  distribution, so the peak model is re-evaluated in three dimensions to
  rebuild the Newton sphere it represents. The model is a cloud of small
  spheres drawn from the distribution as a probability density, so dot spacing
  carries the intensity everywhere rather than showing a single level. Points
  are sampled directly in spherical coordinates and therefore sit on no grid.
* The dot cloud can be written as instanced glTF (``.glb``) as well as STL.
  STL has no way to reuse geometry, so it repeats every sphere in full and its
  size is the dot count times the facet count. glTF stores the sphere once and
  gives each dot a node that refers to it, which makes the facet count nearly
  free: 10000 dots of 320 triangles each are 0.56 MB as glTF against 160 MB as
  STL. Every dot is a child of one named root node, so the cloud opens as a
  single selectable object with the dots identified individually beneath it.
* Exported models carry a physical size, set in millimetres per pixel and
  defaulting to 0.1, so a 490 px distribution becomes a 49 mm object. STL is
  written in millimetres, which is how slicers read it, and glTF in metres, as
  its specification requires, so both open at the same real-world size.
* The Image Generator's 3D export now writes glTF (``.glb``) only, and is sized
  by the diameter of the whole sphere instead of millimetres per pixel. The
  sphere's edge is taken as three widths past the outermost peak, and the pixel
  scale follows from it, so every export opens at the same size whatever its
  peaks. The default of 48.7 mm matches the reference model TestPrint.glb.
* Both PyAbel Studio control panels scroll, by scrollbar, mouse wheel or
  trackpad, so every control stays reachable in a short window. The Windows
  build now waits for its packaged self-tests and fails when one does.
