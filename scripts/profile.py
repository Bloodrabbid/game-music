#!/usr/bin/env python3
"""Профиль трека в цифрах: чем «попавший» трек отличается от «мимо».

Запуск:  python3 profile.py имя=файл.mp3 [имя2=файл2.mp3 ...]
Нужны:   pip install librosa numpy   (на файл уходит 10–30 секунд)

Столбцы:
  темп      оценка BPM; детектор часто ошибается вдвое — сверять на слух
  атак/с    сколько нот и ударов в секунду (плотность событий)
  удар%     доля энергии ударных и щелчков; выше ~15 — слышен бит или барабаны
  низ%      энергия ниже 200 Гц (в динамике телефона почти пропадает)
  серед%    200–2000 Гц
  речь%     2–4 кГц — зона разборчивости речи; под голос чем меньше, тем лучше
  верх%     выше 4 кГц — «блеск», тарелки, шипение
  динам_дБ  разброс громкости между 4-секундными окнами; выше ~4 — нарастания и спады
  паузы%    доля времени, где трек почти замолкает; выше ~5 — фразы с остановками
"""
import sys, warnings
import numpy as np, librosa
warnings.filterwarnings('ignore')

def prof(f, dur=110):
    y, sr = librosa.load(f, sr=22050, mono=True, duration=dur)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    fr = librosa.fft_frequencies(sr=sr, n_fft=2048)
    tot = S.sum() + 1e-12
    band = lambda a, b: S[(fr >= a) & (fr < b)].sum() / tot * 100
    _, p = librosa.effects.hpss(y)
    oenv = librosa.onset.onset_strength(y=y, sr=sr)
    on = librosa.onset.onset_detect(onset_envelope=oenv, sr=sr)
    tempo = float(np.atleast_1d(librosa.beat.beat_track(onset_envelope=oenv, sr=sr)[0])[0])
    rms = librosa.feature.rms(y=y, frame_length=4096, hop_length=2048)[0]
    db = 20 * np.log10(rms + 1e-7)
    w = max(1, int(4 * sr / 2048))
    big = [db[i:i + w].mean() for i in range(0, max(1, len(db) - w), w)]
    ref = np.percentile(db, 95)
    return [round(tempo), round(len(on) / (len(y) / sr), 1),
            round(float((p ** 2).sum() / ((y ** 2).sum() + 1e-12)) * 100),
            round(band(0, 200)), round(band(200, 2000)), round(band(2000, 4000), 1),
            round(band(4000, 11025), 1), round(float(np.std(big)), 1),
            round(float((db < ref - 25).mean() * 100))]

if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cols = ['темп', 'атак/с', 'удар%', 'низ%', 'серед%', 'речь%', 'верх%', 'динам_дБ', 'паузы%']
    print('трек'.ljust(20) + ''.join(c.rjust(10) for c in cols))
    for spec in sys.argv[1:]:
        name, _, f = spec.partition('=')
        if not f:
            name, f = spec.rsplit('/', 1)[-1], spec
        print(name.ljust(20) + ''.join(str(v).rjust(10) for v in prof(f)), flush=True)
