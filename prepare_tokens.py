"""Step 1: turn MUSDB18 songs into EnCodec codebook-0 tokens.

For every song we tokenize three signals:
  mix : the full song          -> used by standard NTP
  voc : the vocal stem         -> used by Dual-NTP
  acc : the accompaniment stem -> used by Dual-NTP
We also store, for every frame, whether the singer is singing (used in the analysis).

Output: tokens.pt (a list with one dictionary per song)
"""
import numpy as np
import torch
import musdb
from scipy.signal import resample_poly
from transformers import EncodecModel

HOP = 320  # EnCodec 24 kHz makes one frame every 320 samples = 75 frames per second

codec = EncodecModel.from_pretrained("facebook/encodec_24khz").eval()


def to_mono_24k(audio):
    """MUSDB gives stereo audio at 44.1 kHz; EnCodec wants mono audio at 24 kHz."""
    mono = audio.mean(axis=1)
    return resample_poly(mono, 160, 294).astype(np.float32)  # 44100 * 160/294 = 24000


@torch.no_grad()
def codebook0(wave):
    """Encode a waveform and keep only the first (coarse) codebook, like YuE's Stage-1."""
    x = torch.from_numpy(wave)[None, None, :]   # shape: (batch=1, channels=1, samples)
    out = codec.encode(x, bandwidth=1.5)         # 1.5 kbps = 2 codebooks
    return out.audio_codes[0, 0, 0]              # codebook 0 -> shape: (frames,)


def sung_frames(voc, n_frames):
    """True for frames where the vocal stem is louder than -40 dBFS."""
    voc = np.pad(voc, (0, max(0, n_frames * HOP - len(voc))))[: n_frames * HOP]
    rms = np.sqrt((voc.reshape(n_frames, HOP) ** 2).mean(axis=1))
    return torch.from_numpy(20 * np.log10(rms + 1e-8) > -40)


def main():
    mus = musdb.DB(download=True)  # downloads the free version: 7-second clips of every song
    songs = []
    for i, track in enumerate(mus.tracks):
        mix = to_mono_24k(track.audio)
        voc = to_mono_24k(track.targets["vocals"].audio)
        acc = to_mono_24k(track.targets["accompaniment"].audio)

        m, v, a = codebook0(mix), codebook0(voc), codebook0(acc)
        T = min(len(m), len(v), len(a))
        sung = sung_frames(voc, T)
        songs.append({"name": track.name, "mix": m[:T], "voc": v[:T], "acc": a[:T], "sung": sung})
        print(f"[{i + 1}/{len(mus.tracks)}] {track.name}: {T} frames, {sung.float().mean():.0%} sung")

    torch.save(songs, "tokens.pt")
    print(f"Saved {len(songs)} songs to tokens.pt")


if __name__ == "__main__":
    main()
