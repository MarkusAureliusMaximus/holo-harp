# Kinect v2 Notes

The original video used TouchDesigner + MediaPipe-style tracking.

For Kinect v2 on Windows:

1. Download and install the official Kinect for Windows SDK 2.0 from Microsoft.
2. Connect the Kinect to a USB 3.0 port (it needs the full bandwidth).
3. Install the Python wrapper:
   ```bash
   pip install pykinect2 comtypes
   ```
4. On modern 64-bit Python you may need the patches described here:
   https://github.com/Kinect/PyKinect2/issues/115

Once working, the depth stream can give you true 3D fingertip positions instead of just 2D image coordinates. That will make the strings feel more spatial.

Kinect body tracking gives you 25 joints per person (including hands), but for finger-level control like the video, MediaPipe on the color stream (or a USB 1080p cam) is usually better for the fingertips. The Kinect depth can still be used to filter out background and give z-depth to the strings.
