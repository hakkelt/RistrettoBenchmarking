# Images

The images behind [Time to accuracy](accuracy.md): for each case and method, the reconstruction of
each toolbox at the first iteration count that reached the target error, next to the reference. They
come from one run of the race on a GPU (MIRT, which has no GPU path, on 8 CPU threads), so a toolbox
that needed a different iteration count on the CPU may differ slightly from the CPU rows of the
charts.

Each image is shown in grey scale from 0 to its own 99.5th percentile. Multi-slice and 3D cases show
the middle slice; cines are videos. "no image" means that the toolbox does not provide the method or
did not reach the target. The breast radial case has no image reference: its target is a held-out
k-space error (see [Method](methods.md)); its reference panel shows the case's reference image, which
that score does not use.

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
