"""
Kinect v2 tracker stub.

To enable:
1. Install Kinect for Windows SDK 2.0
2. pip install pykinect2 comtypes
3. Apply 64-bit patches if needed (see docs/kinect_setup.md)
4. Implement get_frame() to return color frame + hands data
   (recommend running MediaPipe on the Kinect color stream, then
   optionally project landmarks into depth space)
"""

class KinectTracker:
    def __init__(self, config=None):
        self.available = False
        print("[Kinect] Stub loaded. See docs/kinect_setup.md and docs/NEXT_STEPS.md")

    def get_frame(self):
        return None, []

    def release(self):
        pass
