import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from networks.CTMixer.Encoder import pvt_res


def weight_init(module):
    for n, m in module.named_children():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d,nn.BatchNorm1d)):
            nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Sequential):
            weight_init(m)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, (nn.ReLU,nn.AdaptiveAvgPool2d,nn.Softmax)):
            pass
        else:
            m.initialize()
            
class Attention_block(nn.Module):
    def __init__(self, F_g, F_l, F_int,scale_factor):
        super(Attention_block, self).__init__()
        self.scale_factor = scale_factor
        self.W_g = nn.Sequential(
            nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=True),
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(num_features=F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(num_features=F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(num_features=1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x1 * psi
    
class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, act =True):
        super(BasicConv2d, self).__init__()

        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(num_features=out_planes)
        self.act = act
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        if self.act:
            x = self.relu(x)
        return x
    
class FIBlock(nn.Module):
    def __init__(self, in_ch1,in_ch2,out_ch1,out_ch2, num_heads=8, qkv_bias=True, qk_scale=None,attn_drop=0.2,sr_ratio=1):
        super(FIBlock, self).__init__()
        self.num_heads = num_heads 
        head_dim = (in_ch1+in_ch2) // 6  // num_heads 
        self.scale = qk_scale or head_dim ** -0.5
        self.sr_ratio = sr_ratio
        dim_c = in_ch1 // 4
        dim_t = in_ch2 // 2
        self.squeeze_inc = BasicConv2d(in_ch1, dim_c, 3, padding=1)
        self.squeeze_int = BasicConv2d(in_ch2, dim_t, 3, padding=1)
        self.ln_c = nn.LayerNorm(dim_c)
        self.ln_t = nn.LayerNorm(dim_t)
        self.q_c = nn.Linear(dim_c, dim_c, bias=qkv_bias)
        self.k_c = nn.Linear(dim_c, dim_c, bias=qkv_bias)
        self.v_c = nn.Linear(dim_c, dim_c, bias=qkv_bias)
        self.q_t = nn.Linear(dim_t, dim_t, bias=qkv_bias)
        self.k_t = nn.Linear(dim_t, dim_t, bias=qkv_bias)
        self.v_t = nn.Linear(dim_t, dim_t, bias=qkv_bias)
        self.q_ct = BasicConv2d(dim_c+dim_t, (dim_c+dim_t) // 2, 1,padding= 0)
        self.sr_k_t = BasicConv2d(dim_t, dim_t, kernel_size=self.sr_ratio, stride=self.sr_ratio,act=False)
        self.sr_k_c = BasicConv2d(dim_c, dim_c, kernel_size=self.sr_ratio, stride=self.sr_ratio,act=False)
        self.sr_v_t = BasicConv2d(dim_t, dim_t, kernel_size=self.sr_ratio, stride=self.sr_ratio,act=False)
        self.sr_v_c = BasicConv2d(dim_c, dim_c, kernel_size=self.sr_ratio, stride=self.sr_ratio,act=False)
        self.proj_c = nn.Linear(dim_c, dim_c)
        self.proj_t = nn.Linear(dim_t, dim_t)
        self.expand_outc = BasicConv2d(dim_c, in_ch1, 3, padding=1)
        self.expand_outt = BasicConv2d(dim_t, in_ch2, 3, padding=1)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, c, t):
        orig_dtype = c.dtype
        with torch.amp.autocast("cuda", enabled=False):
            c = c.float()
            t = t.float()
            c_in = self.squeeze_inc(c) # [B, C, H , W]
            t_in = self.squeeze_int(t) # [B, C, H , W]

            batch_size = c_in.shape[0]
            channel = c_in.shape[1]
            height = c_in.shape[2]
            width = c_in.shape[3]

            c_in = c_in.view(batch_size, channel, -1).permute(0, 2, 1) # [B, H*W, C]
            c_res = c_in
            c_in = self.ln_c(c_in) # [B, H*W, C]
            t_in = t_in.view(batch_size, channel, -1).permute(0, 2, 1) # [B, H*W, C]
            t_res = t_in
            t_in = self.ln_t(t_in) # [B, H*W, C]

            B, N, C = c_in.shape

            q_c = self.q_c(c_in).reshape(B, height, width, C).permute(0, 3, 1, 2) # [B, C, H, W]
            q_t = self.q_t(t_in).reshape(B, height, width, C).permute(0, 3, 1, 2) # [B, C, H, W]
            q_ct = torch.cat([q_c, q_t], dim=1) # [B, 2C, H, W]
            q_ct = self.q_ct(q_ct) # [B,C,H,W]
            q_ct_out = q_ct
            q_ct = q_ct.view(batch_size, channel, -1).permute(0, 2, 1) # [B, H * W, C]
            q_ct = q_ct.reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # [B, num_head, H*W, C // num_head]

            if self.sr_ratio > 1:
                k_c = self.sr_k_c(c_in.permute(0, 2, 1).reshape(B, C, height, width)) # [B, C, H/S, W/S]
                k_c = self.activation(self.k_c(k_c.view(B, C, -1).permute(0, 2, 1))) # [B, H/S*W/S, C]
                k_c = k_c.reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 3, 1) # [B, num_head, C//num_head, H/S*W/S]

                k_t = self.sr_k_t(t_in.permute(0, 2, 1).reshape(B, C, height, width)) # [B, C, H/S, W/S]
                k_t = self.activation(self.k_t(k_t.view(B, C, -1).permute(0, 2, 1))) # [B, H/S*W/S, C]
                k_t = k_t.reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 3, 1) # [B, num_head, C//num_head, H/S*W/S]

                v_c = self.sr_v_c(c_in.permute(0, 2, 1).reshape(B, C, height, width)) # [B, C, H/S, W/S]
                v_c = self.v_c(v_c.view(B, C, -1).permute(0, 2, 1)) # [B, H/S*W/S, C]
                v_c = v_c.reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 3, 1) # [B, num_head, C//num_head, H/S*W/S]

                v_t = self.sr_v_t(t_in.permute(0, 2, 1).reshape(B, C, height, width)) # [B, C, H/S, W/S]
                v_t = self.v_t(v_t.view(B, C, -1).permute(0, 2, 1)) # [B, H/S*W/S, C]
                v_t = v_t.reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 3, 1) # [B, num_head, C//num_head, H/S*W/S]

            else:
                k_c = self.activation(self.k_c(c_in)) # [B, H*W, C]
                k_c = k_c.reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 3, 1) # [B, num_head, C//num_head, H*W]

                k_t = self.activation(self.k_t(t_in)) # [B, H*W, C]
                k_t = k_t.reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 3, 1) # [B, num_head, C//num_head, H*W]

                v_c = self.v_c(c_in).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 3, 1) # [B, num_head, C//num_head, H*W]
                v_t = self.v_t(t_in).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 3, 1) # [B, num_head, C//num_head, H*W]

            kv_c = k_c @ v_c.transpose(-2, -1) # [B, num_head, C//num_head, C//num_head]
            kv_t = k_t @ v_t.transpose(-2, -1) # [B, num_head, C//num_head, C//num_head]

            c_out = (q_ct @ kv_c).transpose(1, 2).reshape(B, N, C) # [B, H*W, C]
            t_out = (q_ct @ kv_t).transpose(1, 2).reshape(B, N, C) # [B, H*W, C]

            c_out = self.proj_c(c_out) + c_res # [B, H*W, C]
            t_out = self.proj_t(t_out) + t_res # [B, H*W, C]
            c_out = c_out.permute(0, 2, 1).view(batch_size, channel, height, width) # [B, C, H, W]
            t_out = t_out.permute(0, 2, 1).view(batch_size, channel, height, width) # [B, C, H, W]
            c_out = self.expand_outc(c_out) + c
            t_out = self.expand_outt(t_out) + t

        return c_out.to(orig_dtype), t_out.to(orig_dtype), q_ct_out.to(orig_dtype)


    def initialize(self):
        weight_init(self) 


class CTMixer(nn.Module):
    def __init__(self, config, img_size=352, num_classes=3, channel=64, pretrained_backbone=True):
        super(CTMixer, self).__init__()
        self.config = config
        self.num_classes = num_classes

        self.Encoder = pvt_res(
            img_size=img_size,
            patch_size=config.MODEL.CTMIXER.PATCH_SIZE,
            embed_dims=config.MODEL.CTMIXER.EMBED_DIM,
            num_heads=config.MODEL.CTMIXER.NUM_HEADS,
            mlp_ratios=config.MODEL.CTMIXER.MLP_RATIO,
            qkv_bias=config.MODEL.CTMIXER.QKV_BIAS,
            depths=config.MODEL.CTMIXER.DEPTHS,
            sr_ratios=config.MODEL.CTMIXER.SR_RATIO,
            drop_rate=config.MODEL.CTMIXER.DROP_RATE,
            drop_path_rate=config.MODEL.CTMIXER.DROP_PATH_RATE,
            pretrained_cnn=pretrained_backbone,
        )
        
        self.att_cd43 = Attention_block(512, 256, 256, scale_factor=2)     
        self.att_cd32 = Attention_block(256, 128, 128, scale_factor=2)
        self.att_cd21 = Attention_block(128, 64, 64, scale_factor=2)
        self.att_cd42 = Attention_block(512, 128, 128, scale_factor=4)
        self.att_cd31 = Attention_block(256, 64, 64, scale_factor=4)
        self.att_cd41 = Attention_block(512, 64, 64, scale_factor=8)

        self.att_td32 = Attention_block(320, 128, 128, scale_factor=2)
        self.att_td21 = Attention_block(128, 64, 64, scale_factor=2)
        self.att_td31 = Attention_block(320, 64, 64, scale_factor=4)
        
        self.FIBlock1 = FIBlock(in_ch1=256,in_ch2=128,out_ch1=256,out_ch2=128,num_heads=8,sr_ratio=2)
        self.FIBlock2 = FIBlock(in_ch1=128,in_ch2=64,out_ch1=128,out_ch2=64,num_heads=4,sr_ratio=4)
        
        self.conv_c3_1 = nn.Sequential(BasicConv2d(512, 256, 3, padding=1))
        self.conv_c2_1 = nn.Sequential(BasicConv2d(256, 128, 3, padding=1))
        self.conv_c2_2 = nn.Sequential(BasicConv2d(256, 128, 3, padding=1))
        self.conv_c1_1 = nn.Sequential(BasicConv2d(128, 64, 3, padding=1))
        self.conv_c1_2 = nn.Sequential(BasicConv2d(128, 64, 3, padding=1))
        self.conv_c1_3 = nn.Sequential(BasicConv2d(128, 64, 3, padding=1))

        self.conv_t2_1 = nn.Sequential(BasicConv2d(256, 128, 3, padding=1))
        self.conv_t1_1 = nn.Sequential(BasicConv2d(128, 64, 3, padding=1))
        self.conv_t1_2 = nn.Sequential(BasicConv2d(128, 64, 3, padding=1))

        self.out_c = nn.Conv2d(channel, self.num_classes, 1)
        self.out_t = nn.Conv2d(channel, self.num_classes, 1)
        self.out_q_ct1 = nn.Conv2d(channel, self.num_classes, 1)
        self.out_q_ct2 = nn.Conv2d(channel // 2, self.num_classes, 1)


    def load(self, config):
        pretrained_path = config.MODEL.PRETRAIN_CKPT
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        pretrained_dict = None

        if pretrained_path and os.path.isfile(pretrained_path):
            print(f"Loading PVT-v2 pretrained weights from: {pretrained_path}")
            pretrained_dict = torch.load(pretrained_path, map_location=device, weights_only=False)
        else:
            pvt_url = "https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b2.pth"
            try:
                print(f"Local PVT-v2 checkpoint not found; downloading from {pvt_url} ...")
                pretrained_dict = torch.hub.load_state_dict_from_url(
                    pvt_url, map_location=device, progress=True
                )
            except Exception as e:
                print(f"Warning: Could not download PVT-v2 pretrained weights ({e}).")

        if pretrained_dict is not None:
            model_dict = self.Encoder.state_dict()
            state_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict.keys()}
            model_dict.update(state_dict)
            self.Encoder.load_state_dict(model_dict, strict=False)
            print(f"Loaded {len(state_dict)} PVT-v2 pretrained tensors into Encoder.")

    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        outs_c, outs_t = self.Encoder(x)
        c_1 = outs_c[0] # [H/2,W/2,64]
        c_2 = outs_c[1] # [H/4,W/4,128]
        c_3 = outs_c[2] # [H/8,W/8,256]
        c_4 = outs_c[3] # [H/16,W/16,512]
        
        t_1 = outs_t[0] # [H/4,W/4,64]
        t_2 = outs_t[1] # [H/8,W/8,128]
        t_3 = outs_t[2] # [H/16,W/16,320]

        cd_3_1 = self.att_cd43(c_4, c_3)
        cd_3_1 = torch.cat([cd_3_1,c_3],dim=1)
        cd_3 = self.conv_c3_1(cd_3_1)

        td_2_1 = self.att_td32(t_3, t_2)
        td_2_1 = torch.cat([td_2_1,t_2],dim=1)
        td_2 = self.conv_t2_1(td_2_1)

        cd_3, td_2, q_ct_out1 = self.FIBlock1(cd_3,td_2)
        
        cd_2_1 = self.att_cd32(cd_3, c_2)
        cd_2_1 = torch.cat([cd_2_1,c_2],dim=1)
        cd_2_1 = self.conv_c2_1(cd_2_1)
        cd_2_2 = self.att_cd42(c_4, cd_2_1)
        cd_2_2 = torch.cat([cd_2_2, cd_2_1],dim=1)
        cd_2 = self.conv_c2_2(cd_2_2)

        td_1_1 = self.att_td21(td_2,t_1)
        td_1_1 = torch.cat([td_1_1,t_1],dim=1)
        td_1_1 = self.conv_t1_1(td_1_1)
        td_1_2 = self.att_td31(t_3,td_1_1)
        td_1_2 = torch.cat([td_1_2,td_1_1],dim=1)
        td_1 = self.conv_t1_2(td_1_2)

        cd_2, td_1, q_ct_out2 = self.FIBlock2(cd_2,td_1)
        
        cd_1_1 = self.att_cd21(cd_2,c_1)
        cd_1_1 = torch.cat([cd_1_1,c_1],dim=1)
        cd_1_1 = self.conv_c1_1(cd_1_1)
        cd_1_2 = self.att_cd31(cd_3,cd_1_1)
        cd_1_2 = torch.cat([cd_1_2,cd_1_1],dim=1)
        cd_1_2 = self.conv_c1_2(cd_1_2)
        cd_1_3 = self.att_cd41(c_4,cd_1_2)
        cd_1_3 = torch.cat([cd_1_3,cd_1_2],dim=1)
        cd_1 = self.conv_c1_3(cd_1_3)
        
        prediction0 = self.out_c(cd_1)
        prediction1 = self.out_t(td_1)
        prediction_q0 = self.out_q_ct1(q_ct_out1)
        prediction_q1 = self.out_q_ct2(q_ct_out2)

        prediction0_2 = F.interpolate(prediction0, scale_factor= 2, mode = 'bilinear')
        prediction1_4 = F.interpolate(prediction1, scale_factor= 4, mode='bilinear')
        predictionq_0_8 = F.interpolate(prediction_q0, scale_factor= 8, mode='bilinear' )
        predictionq_1_4 = F.interpolate(prediction_q1, scale_factor= 4, mode='bilinear' )
        
        if self.training:
            return prediction0_2, prediction1_4, predictionq_0_8, predictionq_1_4
        else:
            return prediction0_2, prediction1_4


if __name__ == '__main__':
    from config import get_config

    cfg = get_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CTMixer(config=cfg, pretrained_backbone=False).to(device)
    input_tensor = torch.randn(1, 3, 352, 352, device=device)

    model.eval()
    with torch.no_grad():
        pred_cnn, pred_trans = model(input_tensor)
    print("Eval outputs:", pred_cnn.size(), pred_trans.size())

