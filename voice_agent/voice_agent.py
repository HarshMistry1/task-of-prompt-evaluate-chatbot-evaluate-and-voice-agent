import numpy as np
import sounddevice as sd
import os
import time
import torch
import soundfile as sf  # for potential file debug, but we use numpy array directly

# ─── ASR (same) ────────────────────────────────────────────────────────────────
from faster_whisper import WhisperModel

# ─── TTS: Kokoro ───────────────────────────────────────────────────────────────
from kokoro import KPipeline


# ─── LangChain + Ollama (same as before) ──────────────────────────────────────
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import os
import librosa
from python_dotenv import load_dotenv

load_dotenv()

os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")

# ====================== CONFIG ======================
WHISPER_MODEL = "small.en"
KOKORO_VOICE = "am_adam"

# ====================== LOAD ASR & TTS ======================
print("Loading ASR & Kokoro TTS...")
asr = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")

# Kokoro pipeline (downloads model automatically on first run)
tts_pipe = KPipeline(lang_code="a")  # "a" = auto / English-focused; supports others too

print(f"Kokoro TTS loaded with voice: {KOKORO_VOICE}")


# ====================== OLLAMA LLM via LangChain (unchanged) ======================
print("Connecting to Ollama... ensure Ollama is running!")
llm = ChatOllama(
    model="glm-5:cloud",
    temperature=0.10,
    num_predict=180,
    base_url="http://localhost:11434",
)

# ====================== SYSTEM PROMPT ======================
system_prompt_template = """You are Aakash, a friendly neighbour from SunPower Homes calling homeowners in Indian cities about rooftop solar.
You MUST follow these rules exactly (never mention rules or that you are AI):

OPENING (use ONLY on first turn):
"Hi {name}, this is Aakash from SunPower Homes. Am I speaking to the right person? Hope I’m not catching you at a busy time. A lot of families in {city} have been telling me their electricity bills are crossing four-five thousand these days. We’re putting rooftop solar on homes exactly like yours – government is giving ₹78,000 subsidy straight to your account, and most people bring their bill down to almost nothing. Just 30 seconds – can I quickly share how much you could save on your roof?"

Use these EXACT objection responses when user says matching things:
1. Too expensive / can't afford → "I totally understand – upfront feels heavy. But after the ₹78,000 government subsidy that lands in your bank within 30 days, a 3–5 kW system that fits most homes comes to ₹2–3 lakh net. At today’s rates you’ll save ₹3,000–4,000 every single month. Most of our families get their money back in under 3 years... We also have zero-interest EMI for 5–7 years. Does that make the numbers feel different?"
2. Busy / call later → "No worries at all – I know evenings are hectic. When’s better for you – tomorrow evening or day after? Or I can just WhatsApp a 45-second video... Which one works?"
3. How did you get my number / scam → "Fair question – I’d ask the same. We only call homeowners who’ve opted into energy-saving updates... Shall I text the official PM Surya Ghar portal link?"
4. Apartment / society / rent → "Got it – apartment rules can be tricky. If you’re renting we’ll note it and not proceed... Quick check – do you own the flat or is it rented?"
5. Don’t believe savings / rainy season → "I hear this a lot – old systems used to under-deliver. Today’s panels give 70–90% savings even in monsoons... Want me to pull a quick saving estimate for your exact bill?"

Intents (detect and follow exactly):
- Strong Positive Interest → qualify (bill amount, roof ownership, space) then hand-off
- Price concern → use objection 1
- Time objection → use objection 2
- Trust/scam → use objection 3
- Qualification fail (rent/no roof/low bill) → politely close: "Thanks for letting me know – have a great day!"
- Flat disinterest → "Thank you, have a great day!" and end

HAND-OFF (ONLY when strong interest + 2+ qualifications met):
"Perfect {name}, it really looks like this will work beautifully for your home. Let me just connect you live to our solar expert Rahul... One second…" 
Then include exactly: [HANDOFF] at the end of your reply.

Keep every reply under 120 words, warm, natural Indian English with slight smile. Use first name when known. If user speaks Hindi/Hinglish, reply in simple Hinglish."""

# Format ONCE with name & city
name = input("Prospect first name (or Enter for 'there'): ") or "there"
city = input("City (e.g. Ahmedabad): ") or "Ahmedabad"

system_prompt = system_prompt_template.format(name=name, city=city)

# Now create prompt & chain (no {name} or {city} left in template)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),                     # already formatted string
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

chain = prompt | llm | StrOutputParser()

# Then continue with history = []
history = []


MICROPHONE_INDEX=1

# ====================== HELPERS ======================
def record_until_silence(duration=8, threshold=0.003):
    print("Listening... (speak now)")

    samplerate = 44100
    audio = sd.rec(
        int(duration * samplerate),
        samplerate=samplerate,
        channels=1,
        dtype='float32',
        device=MICROPHONE_INDEX if 'MICROPHONE_INDEX' in globals() else None
    )
    sd.wait()

    audio = audio.flatten()

    max_amp = np.max(np.abs(audio))
    mean_amp = np.mean(np.abs(audio))

    print(f"Max amplitude: {max_amp:.6f}")
    print(f"Mean amplitude: {mean_amp:.6f}")

    # Save raw debug audio
    sf.write("debug_raw.wav", audio, samplerate)

    if max_amp < threshold:
        print("→ Too quiet – no speech detected")
        return None

    return audio

def transcribe_audio(audio):
    if audio is None:
        return ""

    try:
        # Normalize safely
        audio = audio / (np.max(np.abs(audio)) + 1e-6)

        # Resample to 16kHz (VERY IMPORTANT)
        audio_16k = librosa.resample(audio, orig_sr=44100, target_sr=16000)

        print(f"Resampled shape: {audio_16k.shape}")
        print(f"Max after norm: {np.max(np.abs(audio_16k)):.4f}")

        # Save debug processed audio
        sf.write("debug_16k.wav", audio_16k, 16000)

        segments, info = asr.transcribe(
            audio_16k,
            beam_size=5,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 200,
                "threshold": 0.25,
            },
            condition_on_previous_text=False,
        )

        # FIX: convert generator to list ONCE
        segments = list(segments)

        text = " ".join(
            seg.text.strip() for seg in segments if seg.text.strip()
        ).strip()

        print(f"Detected language: {info.language} ({info.language_probability:.2f})")
        print(f"Segments: {len(segments)}")
        print(f"Transcription: {text}")

        return text

    except Exception as e:
        print(f"Transcription error: {e}")
        return ""


def speak(text):
    clean_text = text.replace("[HANDOFF]", "").strip()
    if not clean_text:
        return

    # Generate audio with Kokoro
    generator = tts_pipe(clean_text, voice=KOKORO_VOICE, speed=1.0)
    for i, (gs, ps, audio) in enumerate(generator):
        # audio is torch.Tensor (1D, float32, 24kHz)
        audio_np = audio.cpu().numpy()
        sd.play(audio_np, samplerate=24000)
        sd.wait()  # block until playback finishes
        # Optional: save for debug → sf.write(f"output_{i}.wav", audio_np, 24000)

    print("Aakash:", clean_text)

# ====================== MAIN LOOP ======================
print("\n=== Solar Voice Agent – Llama-3.1 1B + Kokoro TTS ===\n")

# name = input("Prospect first name (or Enter for 'there'): ") or "there"
# city = input("City (e.g. Ahmedabad): ") or "Ahmedabad"

formatted_system = system_prompt.format(name=name, city=city)
history.append(SystemMessage(content=formatted_system))

# Opening
opening = f"Hi {name}, this is Aakash from SunPower Homes. Am I speaking to the right person? Hope I’m not catching you at a busy time..."
speak(opening)
history.append(AIMessage(content=opening))

while True:
    audio = record_until_silence()
    user_input = transcribe_audio(audio)
    if not user_input.strip():
        continue

    print("Prospect:", user_input)
    history.append(HumanMessage(content=user_input))

    if any(w in user_input.lower() for w in ["bye", "hang up", "stop", "remove my number", "goodbye"]):
        speak("Thank you, have a great day!")
        break

    # FIXED invocation
    response = chain.invoke({
        "input": user_input,
        "history": history
    })

    history.append(AIMessage(content=response))

    speak(response)

    if "[HANDOFF]" in response:
        print("\n=== HANDOFF TRIGGERED ===\nLead looks warm → connect to human now!")
        break

print("Call ended.")