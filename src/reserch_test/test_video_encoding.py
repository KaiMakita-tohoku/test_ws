"""Real short MP4 regression: accepted inputs must survive muxing."""
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from reserch_test.rl.whole_body.stage1_video import encode_qt


class EncodingTests(unittest.TestCase):
    def test_duration_including_terminal_repeated_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);frames=[]
            for i in range(20):
                frame=p/f'{i:03d}.png';Image.new('RGB',(64,64),(i*10,80,180)).save(frame);frames.append(frame)
            result=encode_qt(frames+[frames[-1]]*10,p/'test.mp4',20)
            self.assertEqual(result['frames'],30)
            self.assertAlmostEqual(result['expected_duration_s'],1.5)
            self.assertAlmostEqual(result['actual_duration_s'],1.5,delta=.1)


if __name__=='__main__':unittest.main()
