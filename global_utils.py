import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F

class DifferentiableAllGather(torch.autograd.Function):

    @staticmethod
    def forward(ctx, input, group):
        ctx.group = group
        world_size = dist.get_world_size(group)
        

        gathered_list = [torch.empty_like(input) for _ in range(world_size)]
        

        dist.all_gather(gathered_list, input, group=group)
        
        return torch.stack(gathered_list, dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        group = ctx.group
        

        grad_input = torch.empty_like(grad_output[0])
        

        input_list = [t.contiguous() for t in grad_output]
        dist.reduce_scatter(grad_input, input_list, op=dist.ReduceOp.SUM, group=group)
        
        return grad_input, None


class GlobalFeatureStitcher(nn.Module):
    def __init__(self, in_channels, sp_h=2, sp_w=2):
        super().__init__()
        self.sp_h = sp_h
        self.sp_w = sp_w
        self.in_channels = in_channels
        
        mid_channels = in_channels // 4
        self.reduce = nn.Conv2d(in_channels, mid_channels, 1)

        self.local_conv = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.global_proc = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=4, dilation=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=8, dilation=8),
            nn.ReLU(inplace=True)
        )
        
        self.fuse = nn.Sequential(
            nn.Conv2d(mid_channels * 2, mid_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1)
        )

        self.expand = nn.Conv2d(mid_channels, in_channels, 1)

    def process_canvas(self, patches):
        """Stitch compressed Halo-extended features in row-major rank order."""
        if len(patches) != self.sp_h * self.sp_w:
            raise ValueError("Expected one feature tensor per spatial partition")
        rows = [torch.cat(patches[i*self.sp_w:(i+1)*self.sp_w], dim=3)
                for i in range(self.sp_h)]
        global_feat = torch.cat(rows, dim=2)
        size = global_feat.shape[-2:]
        feat_local = self.local_conv(global_feat)
        feat_macro = global_feat if size == (64, 64) else F.interpolate(
            global_feat, size=(64, 64), mode='bilinear', align_corners=False)
        feat_macro = self.global_proc(feat_macro)
        if size != (64, 64):
            feat_macro = F.interpolate(feat_macro, size=size, mode='bilinear', align_corners=False)
        return self.fuse(torch.cat([feat_local, feat_macro], dim=1))

    def slice_canvas(self, canvas, x, rank):
        h, w = x.shape[-2:]
        row, col = divmod(rank, self.sp_w)
        return canvas[:, :, row*h:(row+1)*h, col*w:(col+1)*w]

    def forward(self, x):
        if not dist.is_initialized() or dist.get_world_size() != self.sp_h * self.sp_w:
            raise RuntimeError("Initialize the spatial process group before distributed inference")
        reduced = self.reduce(x)
        gathered = DifferentiableAllGather.apply(reduced, dist.group.WORLD)
        canvas = self.process_canvas(list(gathered.unbind(0)))
        return x + self.expand(self.slice_canvas(canvas, x, dist.get_rank()))
