import sys
import io
import torch
from torchinfo import summary
from src.models.generator import ConditionalGenerator
from src.models.discriminator import ConditionalDiscriminator

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def test_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing Model Tests on: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    
    # 1. Initialize models
    netG = ConditionalGenerator(num_classes=3, latent_dim=100, embed_dim=32, ngf=64, channels=3).to(device)
    netD = ConditionalDiscriminator(num_classes=3, ndf=64, channels=3, image_size=64).to(device)
    
    # 2. Test Generator Forward Pass
    batch_size = 8
    dummy_z = torch.randn(batch_size, 100, device=device)
    dummy_labels = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], device=device)
    
    fake_images = netG(dummy_z, dummy_labels)
    assert fake_images.shape == (batch_size, 3, 64, 64), f"Unexpected G output shape: {fake_images.shape}"
    assert -1.05 <= fake_images.min().item() and fake_images.max().item() <= 1.05, "G outputs out of [-1, 1] range"
    print(f"[PASS] Generator Forward Pass: Noise {dummy_z.shape} + Labels {dummy_labels.shape} -> Synthetic Image {fake_images.shape}")
    
    # 3. Test Discriminator Forward Pass on Fake Images
    d_fake_out = netD(fake_images.detach(), dummy_labels)
    assert d_fake_out.shape == (batch_size, 1), f"Unexpected D output shape: {d_fake_out.shape}"
    print(f"[PASS] Discriminator Fake Pass: Images {fake_images.shape} + Labels {dummy_labels.shape} -> Logits {d_fake_out.shape}")
    
    # 4. Test Discriminator Forward Pass on Real Images
    dummy_real = torch.randn(batch_size, 3, 64, 64, device=device)
    d_real_out = netD(dummy_real, dummy_labels)
    assert d_real_out.shape == (batch_size, 1), f"Unexpected D output shape: {d_real_out.shape}"
    print(f"[PASS] Discriminator Real Pass: Images {dummy_real.shape} + Labels {dummy_labels.shape} -> Logits {d_real_out.shape}")
    
    # 5. Model Summaries and Parameter Counts
    print("\n" + "="*50)
    print("CONDITIONAL GENERATOR SUMMARY")
    print("="*50)
    g_summary = summary(netG, input_data=[dummy_z, dummy_labels], device=device, verbose=0)
    print(g_summary)
    
    print("\n" + "="*50)
    print("CONDITIONAL DISCRIMINATOR SUMMARY")
    print("="*50)
    d_summary = summary(netD, input_data=[dummy_real, dummy_labels], device=device, verbose=0)
    print(d_summary)

if __name__ == "__main__":
    test_models()
