"""RUI backbone with the full Global Feature Stitcher (MGC-PU)."""
from Network.Network import UNet
from global_utils import GlobalFeatureStitcher


class Global_UNet(UNet):
    def __init__(self, sp_h=2, sp_w=2):
        super().__init__()
        self.global_stitcher = GlobalFeatureStitcher(1024, sp_h, sp_w)

    def encode(self, x):
        x1, s1 = self.down1(x)
        x2, s2 = self.down2(x1)
        x3, s3 = self.down3(x2)
        x4, s4 = self.down4(x3)
        return self.res(x4), (s1, s2, s3, s4)

    def decode(self, x, skips):
        s1, s2, s3, s4 = skips
        x = self.up1(x, s4)
        x = self.up2(x, s3)
        x = self.up3(x, s2)
        x = self.up4(x, s1)
        return self.outc(x)

    def forward(self, x):
        bottleneck, skips = self.encode(x)
        return self.decode(self.global_stitcher(bottleneck), skips)

    def forward_serial(self, patches):
        """Same four-partition computation on one device; no memory-saving claim."""
        encoded = [self.encode(p) for p in patches]
        gfs = self.global_stitcher
        canvas = gfs.process_canvas([gfs.reduce(x) for x, _ in encoded])
        return [self.decode(x + gfs.expand(gfs.slice_canvas(canvas, x, i)), skips)
                for i, (x, skips) in enumerate(encoded)]
