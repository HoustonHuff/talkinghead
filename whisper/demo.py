import whisper

model = whisper.load_model("tiny")

# load audio and pad/trim it to fit 30 seconds
breakpoint()
audio = whisper.load_audio("/data/wav2lip_datasets/hdtf_flames/RD_Radio27_000/000001/audio.wav")
audio = whisper.pad_or_trim(audio)

# make log-Mel spectrogram and move to the same device as the model
mel = whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels).to(model.device)

# detect the spoken language
_, probs = model.detect_language(mel)
print(f"Detected language: {max(probs, key=probs.get)}")

# decode the audio
options = whisper.DecodingOptions()
result = whisper.decode(model, mel, options)

# print the recognized text
print(result.text)