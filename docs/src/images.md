# Images

Ristretto's reconstruction of each case and method at the first iteration count that reached the
race target of [Time to accuracy](accuracy.md), next to the reference and their difference. The images
come from one run of the race on a GPU. Ristretto's image is scaled to the norm of the reference, as
the error metric does; the difference is amplified by the factor in its title, the same for every
method of a case, and its NRMSE is computed over the whole image, volume or cine.

Multi-slice and 3D cases show the middle slice; cines are videos. The cardiac cine (OCMR) is shown at
its prescribed field of view (360 mm × 292.5 mm) with its rectangular pixels. The breast radial case is
scored by held-out k-space error, not against its reference image (see [Method](methods.md)), so its
NRMSE here is for orientation only.

## Shepp–Logan 2D, 1 coil

![Shepp–Logan 2D, 1 coil](assets/gallery/shepp_logan_2d_1ch_cartesian.png)

## Shepp–Logan 2D, 8 coils

![Shepp–Logan 2D, 8 coils](assets/gallery/shepp_logan_2d_8ch_cartesian.png)

## Shepp–Logan 2D radial, 8 coils

![Shepp–Logan 2D radial, 8 coils](assets/gallery/shepp_logan_2d_8ch_radial.png)

## Shepp–Logan multi-slice, 8 coils

![Shepp–Logan multi-slice, 8 coils](assets/gallery/shepp_logan_multislice_8ch_cartesian.png)

## Shepp–Logan 3D, 8 coils

![Shepp–Logan 3D, 8 coils](assets/gallery/shepp_logan_3d_8ch_cartesian.png)

## Torso cine, 8 coils

![Torso cine, 8 coils](assets/gallery/torso_cine_8ch_cartesian.mp4)

## Torso cine radial, 8 coils

![Torso cine radial, 8 coils](assets/gallery/torso_cine_8ch_radial.mp4)

## Brain 2D (M4Raw)

![Brain 2D (M4Raw)](assets/gallery/real_2d_multichannel_cartesian.png)

## Breast 2D radial (fastMRI)

![Breast 2D radial (fastMRI)](assets/gallery/real_2d_multichannel_radial.png)

## Brain multi-slice (M4Raw)

![Brain multi-slice (M4Raw)](assets/gallery/real_multislice_multichannel_cartesian.png)

## Knee 3D (mridata.org)

![Knee 3D (mridata.org)](assets/gallery/real_3d_multichannel_cartesian.png)

## Cardiac cine (OCMR)

![Cardiac cine (OCMR)](assets/gallery/real_cine_multichannel_cartesian.mp4)
