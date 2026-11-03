# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: genmodels-hse (3.12.x)
#     language: python
#     name: python3
# ---

# %% [markdown] id="view-in-github"
# <a href="https://colab.research.google.com/github/Murcha1990/GenModels_AI26/blob/main/Hometasks/Base/GenDL_HT1_base_2026.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

# %% [markdown] id="wQ2DRg1TS_np"
# # Домашнее задание - 1 (базовая группа)
#
# В этом домашнем задании вы потренируетесь решать задачу speech-to-text.
#
# Вы не будете тренировать сложную архитектуру с нуля, а попробуете решить эту задачу, пройдя по пайплайну, в котором задача разбита на несколько простых шагов.
#
# - В этом задании мы призываем вас по-максимуму использовать документацию моделей и получить опыт написания кода без заготовок

# %% [markdown] id="hw1_motivation"
# ## Зачем это задание в нашем курсе про генеративные модели
#
# Обучать генеративные модели интереснее всего — это понятно. Но сначала полезно один раз пройти весь пайплайн целиком: взять предобученную модель, измерить, где она ошибается, собрать данные под эту ошибку, дообучить, измерить снова. Этот цикл не зависит ни от задачи, ни от модальности — дальше в курсе вы будете крутить его же, только для изображений.
#
# Задачу мы выбрали такую, где есть однозначная метрика. WER считается по эталонной расшифровке, и вы сразу видите, помогло ваше изменение или нет. В генерации картинок обратная связь честной уже не будет, поэтому тренируемся там, где она есть.

# %% [markdown] id="_p9lL-VPdDCo"
# ![image.png](data:image/png;base64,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)

# %% colab={"base_uri": "https://localhost:8080/"} id="LHP5e6rrEXzd" outputId="cc00ca88-91d8-4f65-dcbf-a7f36be29c01"
# # %pip install -q evaluate

# %% [markdown] id="xJTV1KLsgF99"
# ## Шаг 1 (1 балл)
#
# * Возьмите датасет https://disk.yandex.ru/d/v2Hipv7XG4fEDQ, содержащий русскоязычные аудиозаписи
#
# * Примените модель [whisper-small](https://huggingface.co/openai/whisper-small) из HF для определения сказанного в аудио.
#
# * Выведите результат работы модели для 10 случайных аудио из датасета
#
# Не стесняйтесь пользоваться документацией и источниками знаний из интернета!

# %% [markdown] id="501a3147"
# Список аудио — в `urls_normalized.tsv`. Скачиваем их в папку `audio/`; при перезапуске уже скачанные пропускаются.

# %% id="GBIYfUYn0Ds5"
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
import soundfile as sf
import torch
import soxr
from tqdm.auto import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

pd.set_option("display.max_colwidth", None)

# %% id="LNAfEqGY-a_k"
SEED = 3
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# %% id="k50n9-ln-dTN"
URLS_PATH = Path("urls_normalized.tsv")
AUDIO_DIR = Path("audio")
AUDIO_DIR.mkdir(exist_ok=True)

urls = [line.strip() for line in URLS_PATH.read_text().splitlines() if line.strip()]
df = pd.DataFrame({"url": urls})
df["path"] = df["url"].map(lambda u: AUDIO_DIR / ("_".join(u.split("/")[-2:]) + ".wav"))


def download(url: str, path: Path) -> None:
    if path.exists():
        return
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    path.write_bytes(resp.content)


with ThreadPoolExecutor(max_workers=8) as pool:
    list(tqdm(pool.map(download, df["url"], df["path"]), total=len(df), desc="download"))

print(f"Аудиофайлов: {len(df)}")

# %% [markdown] id="a82490da"
# Записи в стерео 44.1 кГц, а whisper ждёт моно 16 кГц: усредняем каналы и пересэмплируем.

# %% colab={"base_uri": "https://localhost:8080/", "height": 367, "referenced_widgets": ["1c22b741c49a414f8375650012e66011", "22c9bc45c41145f78e292f7c8f92b909", "007237551c7c407294e71cf376e4895d", "a236b4eb11fa4540af170c6019b807ba", "33a3caf17e234029ae73cf638b3d734c", "951300d4a16347ae86cd8ff4e2de3a78", "01f010c9e23040d1a3b1773bebf60497", "b03e90de1f6e43c0bd83d6f44386b1fb", "ec526e9784eb447e8c8e8c728a9bea87", "ffe22a05d75342fea12e13b333e4c562", "a811d872c4fb422e81218b5ce217b8c0"]} id="34b93617" outputId="2d552a54-41dd-47be-d4eb-d0a09853a6b4"
TARGET_SR = 16000


def load_audio(path: Path) -> torch.Tensor:
    data, sr = sf.read(path, dtype="float32", always_2d=True)  # (time, channels)
    mono = data.mean(axis=1)
    # пересэмплируем в 16 кГц
    if sr != TARGET_SR:
        mono = soxr.resample(mono, sr, TARGET_SR)
    return torch.from_numpy(mono)


audios = [load_audio(p) for p in tqdm(df["path"], desc="load")]
df["duration_s"] = [len(w) / TARGET_SR for w in audios]
df["duration_s"].describe().round(2)

# %% [markdown] id="aef8d32c"
# Все записи короче 30 секунд, поэтому подаём их в whisper целиком. Язык и задачу задаём явно: на коротких записях автоопределение языка иногда ошибается.

# %% colab={"base_uri": "https://localhost:8080/", "height": 554, "referenced_widgets": ["973e07b169b14ccda3e271517073e701", "c2743f9548e249359f62395456ad0816", "7ee9fdfa104f4f6c858f5676e6fa3619", "f32446c3635c43039537ea7240c93c23", "ec9c25771dd440ed9ceed7b66b8d9da7", "aae4701530424388b6fc42fb6686cc06", "7f2ff3b4dc5c46cc9bf4e57b84a10357", "0c1d4931d9d049afb542c34916c12803", "b532238ac21c49fd861b729d5c3cc685", "f0ba25e27c954df2b1e7c69036b036af", "7a80d24b9f88407caa6f446aa7773ec4", "10e7949cc0aa4679895138d477427807", "f33c0664a4234014930d60fbfa1dfed1", "fc5d4d503eaf4cb3928f8eb0d866d3b3", "c86e1e3d5b0e4db1bb1e7e8ed5823e97", "c44161c7179242fe9d1bc81629df3862", "4ce03cca1a124e3fb22f7e411a386db2", "9204a88b10a3466aa327811fc3e22cb3", "c72a29f0211f4fc4a293281a7e701b2c", "3668039dd024449d9a3a0982c4aa2b22", "48ef7618edba41d08d0238b51c5812a4", "4a0e14aa25904b92841f4ab178be7237", "5a5d86dc2e9b4a58977f7031a06e056f", "6c6bf1e78d1d4398b04272db24553005", "8d8591f7f1f84d38a8c596c8766a3aa5", "248a2146a59d45fda0a4cf521ea42fcc", "c9acb883b13a41dfa76ad9f6991d3682", "3e117f45d311432da503b12498c9229a", "b214e1a1ce364dae9ede9ef0924d3347", "e91dace6b1704e27bc520649dfa447e7", "c3ea6fc75c294780bfc22cc150b01ca5", "3521413a4c6941d0998632b0ea73060b", "a79512e6a1ab4253a37a05352d857db7", "8f16e0d1252a4c8da8ad1adc8f85c22a", "70c2ae1ea11d40ccb995a5c2b00be978", "2e32f9fe99a34c63a6bbdfb630fecdc7", "86a4a173b4ac4643a6a95e01635af608", "f66f5d6d8a0b4bcab9163c07f7ab51a9", "bb13cdeb300f4adca0eddfa848ee423e", "6ff41618aae942c1832b863a262b9c56", "a66e18cdfc3149d0bab645fd432df761", "ba17ae3e4caf4a07b4bfd108dfe3cd13", "54002c3140d9422abf0b37965260d2ec", "071deb44614b4682a8ed26b3b422c5e0", "b7507e4071844365b2bc9b2216e59171", "9fd83e13547e4d22bc36febd2d9d1fea", "fb09646f1eaa4aa683965f2ade27c22d", "22a7f03e513a4691b208c00cdd470cba", "832faf3ba3f549c4affb6999eea0ba51", "c232fc1f6af94a2db0d21cfb56077457", "8f91c39c479e4969971980b7a8f5c466", "f7959dcceab04f94802d753bb23852dd", "c63820a249d64e90bcf82effd167a3e3", "c71f6abd4a784f438f917bdab7d273b7", "794afc2176a446ff8885342e296cb14f", "f59821ecd69942379e19a9da4399fc5f", "0f3684bf72064cb08bc0bbbbed8fb2ba", "7e600ac1e2b049759d4765bc45e79657", "a60c8f1228b9490cb7e0268ff02f37a8", "4aadfdbd32354dac9a184bf7449cd97b", "0e0c9ad547ad49a59b516042868621b7", "237c48d63e5f4299b4ec5c8ffc0e7b2e", "bcd54bba6f23452c84beabcdab19818c", "02af172a754c4058943b5f11fdfe724f", "bf38d320a43b4f94b874070cb039c394", "d9fd788cb4924d08a831460790b2f18d", "7f25ae17739f45b5aa1aafa523874831", "c99aa46345134507890b00d515e8fdf9", "9958220e186b49ffa14cf1bd717bb2e9", "cff7dc0a48f84c569031ae729b22459b", "f681d2ec81d2425a937c3c285554628d", "57d3f78ffebe41d5acba38344529199a", "79973089f3784e5a854adc08ea23aa69", "fbd8dbdd277047e8aee84bfa2d22b147", "673864d41e974c7c8ebc69571de1ec19", "86598beda58b4cb9830a7fc5f8ad81b1", "010504f0f4c54ee2accc5d155658f89a", "d171a2acc2b846b8af7b73d645127e48", "da30f121190f4830b8339d07161c2156", "ad335ec7d7ac462b9427ceca9244a95b", "5db7c8aef7e04e48a26dea1d9f5f014c", "acc2061b16d9454ea3a3b0ecee6ce785", "9a74d365a7a24e70b1190c48ac316cd6", "f15399c342214256866ab184f3976b97", "667f64e7bad6469caf5617ae9b609b45", "97c36e8beebf424994014e0dcf04c8de", "f9034d7090024ba3ac6186df7fa325d8", "e16794fb90e84b35828f6886f82e2ba7", "3015e0a0562d463db4e224595d7faaee", "7a5c2a6cdf554af09cd9092b60f3b942", "9199ab9031fd449b939a0e1cc3872d6c", "80e434613c4c4e7caec16f5433e5386e", "3906983ca4204df391cb918cdae8fea5", "161c7e583b0b4ecfa5cc7cd4076af7f2", "838ac6710ac340b69d891cc376454973", "9b353f8220484dc4a3eb2479e97467b5", "ec6caa10c91d45718003bc27968f7a35", "990d88b37b184e43ad3eb49782cad2c3", "9ae3ab731a8f4103bb3a2ed8eff80a5a", "2aba262691214aeab375dd46e11d9987", "21351b90eadc4bd3a9dc5d623d6aefdd", "3c82def2a57a43e0ad0e275b17260da6", "8a7a7c60340942f69530c82edf27f679", "16b7b4db8b0844178e966845ea9e11e2", "b34d093ef1cb45eaaf3ab2b734d24b51", "329da41b6fb941dea79f3327050cd86a", "78b8130e6b134205b9103d6104132e11", "5282fb493a424caeaee236e63dd1a30a", "75ac0e39338c457e95c724411732bb24", "692d734795e941d4bd8476405adb13b0", "102dbbdfab6144169211d67c5f930881", "945a1938a29e4c349093a61babfed67e", "2b42642c917548689ca04872e0c1667b", "8c7e1dfb89bc4fa393047adcf7f39997", "fa5c83488423439285536706a4b64feb", "9db5ce9f99e249fcbc26fee98f5fed68", "e56cd025c3034f02a8b1791fa38dac52", "dba090652e5c4665ae491dc8f10251b8", "cb2f99e473344f8aa8a2269c30342ae8", "39797a8c5e4049199247bdcc48836318", "e88a459de2624598ada5e77ca338d27f", "fb2cee15db7c492384c806b17c9cc7b0", "98b9793816464990947ec3255f43c694", "a40f65fb0e8f41e3b11fc4b07a50e742", "1ed94a132a6c48789fd852f4a8fa649c", "f1aadc828fdc4a7a87ef4345438aa5f0", "84310a14916a4715bb2b1e5188d6811f", "97d36b99817841b4b627c824d59a37a0", "cd0ccc794f104929af9356280aa3e43b", "a266628c56994666b23a2e7b3e511eae", "ef5c8b1ebd564fcaaaa58494e8addfb0", "0d1fddbd1374441593b8c0bf39b8bfe3", "e10dfcd1a0ee4c05ba9f2e3f651d602c", "987f41ecf1ff492b999f3cea3221e064", "879182af16c147cd94c4578232491e44", "3a85c6da8f3f49639f9154d35238fc3c", "1933ecbda96644e5a9bf79b2c8809551", "c081a5f8c72a4c7cb231a2469ccf14d4", "f12ddb7a936f48ada221b08c342b83eb", "1403d70422c54195b2ad689c9b073621", "668ba27e56d24a2fadbde19c51a1d655", "5e6f4d0168604fe482693f6fe7fd7d47", "6bdad7c9e7d04ab9a624824710e4db89", "a0969582465d43ef868130ac877de59d", "4ec07424344b4f05b2dbfa64aa89c6b1", "2b038f78ebe44833b1cc9dca82a94c6c", "99e038a4e93c4acbbd699d233f42743e", "905707cff6f2474684b8a9e5758ed9dc", "0727219c04174d909a6d5ac275cc847b", "663a737a804343c7b7b0b457eb0ad192", "6bb44b408679486a8d2cb15f7090d8f1", "3698063e577047bead9e6f6076784583", "e059f27e5f0042edb2f94163bdd67e5d", "a445686134fe464e8d27fb81d987d447"]} id="4c64890b" outputId="37cd3b61-aa94-48c6-f9f9-94aa862d75b2"
ASR_NAME = "openai/whisper-small"
processor = WhisperProcessor.from_pretrained(ASR_NAME)
asr_model = WhisperForConditionalGeneration.from_pretrained(ASR_NAME).to(device).eval()


@torch.inference_mode()
def transcribe(waves: list[torch.Tensor], batch_size: int = 16, language: str | None = "russian",
               **generate_kwargs) -> list[str]:
    """language=None — язык определяет сама модель."""
    texts = []
    for i in tqdm(range(0, len(waves), batch_size), desc="whisper"):
        batch = [w.numpy() for w in waves[i : i + batch_size]]
        features = processor(batch, sampling_rate=TARGET_SR, return_tensors="pt").input_features.to(device)
        ids = asr_model.generate(features, language=language, task="transcribe", **generate_kwargs)
        texts.extend(t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True))
    return texts


df["whisper"] = transcribe(audios)
df[["path", "whisper"]].to_csv("whisper_small_transcripts.csv", index=False)
print(f"device: {device}")

# %% [markdown] id="cf066035"
# Расшифровки сохраняем в `whisper_small_transcripts.csv`. Ниже 10 случайных примеров — с фиксированным seed, чтобы в шаге 2 взять те же записи.

# %% colab={"base_uri": "https://localhost:8080/", "height": 363} id="325e9573" outputId="c7acb421-c68b-466e-e17e-3c4acc101bf6"
sample = df.sample(10, random_state=SEED)
sample[["whisper", "duration_s"]]

# %% [markdown] id="6rrbQapLh7w5"
# ## Шаг 2 (1 балл)
#
# Текст распознается с ошибками.
# Попробуйте исправить ошибки с помощью готовой (предобученной) модели spell correction.
#
# Выведите на экран 10 текстов с предыдущего шага и их исправления с помощью модели https://huggingface.co/UrukHan/t5-russian-spell.

# %% [markdown] id="98f55e32"
# По карточке модели на вход подаётся текст с префиксом `Spell correct: `, длина входа ограничена 256 токенами.

# %% colab={"base_uri": "https://localhost:8080/", "height": 49, "referenced_widgets": ["0447ec6f7bd94c418dcc2ac491218c4a", "230377d345f24fedb25a02e883ddf361", "b48eec0d974e41429b3308aa83db789b", "c3d4d98080a243ca8cf9dfef49ab7b1b", "e52c63f7683a43469b89e4cd6c7dc851", "63faa83ba96646a3ba50bbfaa2af115f", "b0368a682a514d47bbed134a59b0f00c", "5ed7226eb8454251b81b9b5f04e7ea77", "46d4b516967f409c81703801efcc297b", "28dc73c7b9a2472e953d340c9b66beba", "d93b99bd8d634470bef5788a8e73e735"]} id="zm2dmUVP_N2_" outputId="8e781ba6-bc1e-4e57-d6d8-3fac6a2c3271"
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

SPELL_MODEL_NAME = "UrukHan/t5-russian-spell"
SPELL_PREFIX = "Spell correct: "
spell_tokenizer = AutoTokenizer.from_pretrained(SPELL_MODEL_NAME)
spell_model = AutoModelForSeq2SeqLM.from_pretrained(SPELL_MODEL_NAME).to(device).eval()


# %% colab={"base_uri": "https://localhost:8080/", "height": 400} id="6EJIcfzWL7Ox" outputId="bc62396f-a331-465b-a8e8-cdbc54cb7300"
@torch.inference_mode()
def spell_correct(texts: list[str], model=spell_model, tokenizer=spell_tokenizer, prefix: str = SPELL_PREFIX,
                  batch_size: int = 16) -> list[str]:
    """Исправление текстов seq2seq-моделью; по умолчанию предобученная t5-russian-spell, в шагах 4-6 — дообученные."""
    fixed = []
    for i in range(0, len(texts), batch_size):
        batch = [prefix + t for t in texts[i : i + batch_size]]
        enc = tokenizer(batch, padding="longest", truncation=True, max_length=256, return_tensors="pt").to(model.device)
        # одинаково для всех моделей: жадный выбор и ответ не длиннее входа в 1.5 раза
        max_length = int(enc["input_ids"].shape[1] * 1.5) + 10
        ids = model.generate(**enc, num_beams=1, max_length=max_length)
        fixed.extend(tokenizer.batch_decode(ids, skip_special_tokens=True))
    return fixed


sample["t5_spell"] = spell_correct(sample["whisper"].tolist())
sample[["whisper", "t5_spell"]]

# %% [markdown] id="xpXtmy6GiDk3"
# ## Шаг 3 (2 балла)
#
# Соберите данные для дообучения модели выше. Для дообучения мы предлагаем вам использовать бесплатный api Groq: https://console.groq.com/docs/quickstart
#
# Разберитесь с тем как пользоваться api (мы немного поможем вам с этим кодом ниже) и с его помощью соберите датасет (можно в несколько запросов).
#
# - **0.5 балла** ставится за сбор датасета размером >1000 строк и сохранение в локальный файл/файлы
#
# - **еще 0.5 балла** ставится за [создание huggingface dataset](https://huggingface.co/docs/datasets/create_dataset) (через использование библиотек datasets и huggingface) и [сохранение собранного датасета напрямую в HuggingFace](https://huggingface.co/docs/datasets/upload_dataset)
#
# - **еще 1 балл** ставится за сбор датасета размером >1000 строк, на котором путем дообучения получится увеличить качество исправления опечаток в поставленной задаче (см. шаг 6) по сравнению с качеством прогноза той же, но предобученной модели
#
# P.S. Если у Вас нет VPN, то можете воспользоваться другой LLM на Ваш выбор (можно, например, этим https://ollama.com/).

# %% [markdown] id="o62CiuSLWJFQ"
# ### Подсказка (промт-бейзлайн)
#
# Вам нужно придумать хороший промпт для модели, чтобы подсобрать обучающих данных.
#
# Начать можно с этого:
#
# ```
# examples_per_request = 10
#
# asr_prompt = f"""Сгенерируй {examples_per_request} примеров исправления ошибок
# распознавания речи на русском языке.
#
# Верни JSON:
# [{{"input": "текст с ошибками", "output": "исправленный текст"}}]
# """
# ```
#
# Соберите этим промптом штук 30 примеров и посмотрите на них глазами. Скорее всего, вы заметите часть из следующего:
#
# - предложения повторяются от запроса к запросу, а тематика однообразная и неподходящая
# - ошибки не похожи на то, что реально выдал whisper на шаге 1 — сравните с его расшифровками
# - в выборке нет ни одного примера, где исправлять нечего (input == output)
# часть ответов не парсится, потому что модель дописала пояснение до или после JSON
# - длина предложений скачет от двух слов до абзаца
#
# Каждый из этих пунктов — направление для правки промпта. Подумайте:
#
# - что модель должна знать про задачу, чтобы генерировать релевантные ошибки, и как ей это сообщить
# - какие типы ошибок ASR вы видели на шаге 1 и стоит ли перечислить их явно
# - как заставить модель не писать ничего, кроме JSON
# - как добиться разнообразия между запросами, если промпт каждый раз один и тот же
# - что произойдёт с дообученной моделью, если в данных нет ни одного корректного предложения
#
# Правьте промпт по одному изменению за раз и смотрите, что поменялось в выдаче. Перед сохранением датасета не забудьте убрать дубликаты — их будет больше, чем кажется.
#

# %% [markdown]
# ### Как я собирал данные
#
# Сначала с моим VPN не открывался Groq, поэтому начал с Gemini. Методика там простая: берём случайную тему (фильмы, актёры, писатели…) и группу букв, и модель сама придумывает правильные названия и имена, а к ним — варианты с ошибками распознавания. Пробовал несколько моделей Gemini: flash-lite выдавала мусор, 3.5-flash и 3.8-flash давали хорошие пары, но на бесплатном тарифе у них всего 20 запросов в сутки. Так набралось 260 пар (после чистки 237), они лежат в `asr_pairs_raw.jsonl` и вошли в итоговый датасет. Потом проблемы с доступом начались и у Gemini.
#
# С другим VPN заработал Groq, дальше сбор шёл через него. Код с Gemini вынес в отдельный ноутбук `HW1_gemini.ipynb`, чтобы не загромождать этот; если он нужен для проверки, пришлю.
#
# Модели Groq, в отличие от Gemini, плохо придумывали объекты сами: выдумывали несуществующие книги и людей и игнорировали буквы. Поэтому подход поменял — об этом ниже.

# %% id="3epkiidmCJmi"
# # !pip install -q  google-genai datasets huggingface_hub torcheval

# %% id="csnCXogoE0r_"
import random
import time
from groq import Groq
from dotenv import load_dotenv
import json
import re
import os

# %% colab={"base_uri": "https://localhost:8080/", "height": 193} id="omfpHWfnEc7N" outputId="7b7cb477-be62-48dd-dec7-cc7cfc14de0b"
load_dotenv()  # GROK_KEY и HF_TOKEN из .env в корне репозитория

client = Groq(api_key=os.environ["GROK_KEY"], timeout=120)  # без таймаута зависший запрос висит бесконечно
random.seed(SEED)

# Порядок выбран по сравнению моделей ниже: первая основная, остальные — на случай исчерпания её суточного лимита.
# Бесплатный тариф Groq, на каждую модель отдельно: 30 запросов/мин, 1000/сутки, 8K токенов/мин, 200K токенов/сутки.
LLMS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
TPM = 8_000


# %% colab={"base_uri": "https://localhost:8080/", "height": 310} id="cOYbKaioNGvO" outputId="8f15565b-e37d-4924-daff-89c3403491fd"
# Эталоны к шагу 5 (url -> правильный текст). Здесь они нужны, чтобы выкинуть их из обучающих данных,
# иначе дообученная модель просто запомнит тестовые ответы. В шаге 5 по ним считаем WER.
def normalize(text: str) -> str:
    text = str(text).lower().replace("ё", "е")
    text = re.sub(r"[^\w\s]|_", " ", text)
    return " ".join(text.split())


def yadisk_download(public_url: str, dst: str) -> None:
    api = "https://cloud-api.yandex.net/v1/disk/public/resources/download"
    href = requests.get(api, params={"public_key": public_url}, timeout=30).json()["href"]
    Path(dst).write_bytes(requests.get(href, timeout=60).content)



# %%
yadisk_download("https://disk.yandex.ru/d/SPJU3lCt_cMDcw", "result_array.json")
refs = pd.DataFrame(json.load(open("result_array.json", encoding="utf-8")))
test_texts = set(refs["text"].map(normalize))
print(f"Эталонов: {len(refs)}")
refs.head()

# %% [markdown]
# ### Объекты из Wikidata, ошибки от LLM
#
# Раз модели выдумывают объекты, пусть не придумывают их вовсе:
#
# 1. Реальные фильмы, книги и людей с русскими названиями берём из [Wikidata](https://query.wikidata.org) — по 150 самых известных на каждую тему.
# 2. LLM получает список из 20 объектов и для каждого пишет, как его мог бы записать whisper. Правильный ответ всегда наш, так что ошибиться модель может только в `input`.

# %% id="9OmojONoNNsf"
from num2words import num2words

RU_COUNTRIES = "wd:Q159 wd:Q15180 wd:Q34266"  # Россия, СССР, Российская империя

# Тема -> (work: тип объекта P31 / human: профессия P106, их Q-идентификаторы, страна, минимум языковых версий статьи)
WIKIDATA = {
    "названия зарубежных фильмов в русском прокате": ("work", ["Q11424"], "foreign", 40),
    "названия советских и российских фильмов": ("work", ["Q11424"], "russian", 8),
    "названия мультфильмов и аниме": ("work", ["Q202866", "Q20650540", "Q63952888", "Q581714"], None, 15),
    "имена и фамилии зарубежных актёров и актрис": ("human", ["Q33999", "Q10800557"], "foreign", 50),
    "имена и фамилии зарубежных музыкантов и исполнителей": ("human", ["Q177220", "Q639669", "Q488205", "Q36834"], "foreign", 50),
    "российские писатели и поэты в формате «фамилия имя отчество»": ("human", ["Q36180", "Q49757", "Q6625963"], "russian", 15),
    "учёные и изобретатели": ("human", ["Q169470", "Q593644", "Q170790", "Q205375", "Q864503", "Q11063"], None, 60),
    "философы и исторические личности": ("human", ["Q4964182", "Q116", "Q1402561"], None, 70),
    "художники и архитекторы": ("human", ["Q1028181", "Q42973", "Q1281618"], None, 50),
    "спортсмены": ("human", ["Q937857", "Q10833314", "Q11338576", "Q11774891", "Q3665646", "Q10349745", "Q10873124", "Q13219587", "Q10843402", "Q11513337"], None, 40),
    "режиссёры": ("human", ["Q2526255"], None, 40),
    "названия книг": ("work", ["Q7725634", "Q8261", "Q47461344"], None, 25),
    "названия сериалов": ("work", ["Q5398426"], None, 30),
}


def build_query(kind: str, qid: str, country: str | None, min_links: int, limit: int) -> str:
    prop, country_prop = ("wdt:P31", "wdt:P495") if kind == "work" else ("wdt:P106", "wdt:P27")
    country_filter = {
        "foreign": f"FILTER NOT EXISTS {{ ?item {country_prop} ?c . VALUES ?c {{ {RU_COUNTRIES} }} }}",
        "russian": f"?item {country_prop} ?c . VALUES ?c {{ {RU_COUNTRIES} }}",
        None: "",
    }[country]
    return f"""
SELECT DISTINCT ?item ?label ?links WHERE {{
  ?item {prop} wd:{qid} ; wikibase:sitelinks ?links .
  FILTER(?links >= {min_links})
  {country_filter}
  ?item rdfs:label ?label . FILTER(LANG(?label) = "ru")
}} ORDER BY DESC(?links) LIMIT {limit}"""


def fetch_wikidata(query: str, attempts: int = 3) -> list[dict]:
    for attempt in range(attempts):
        try:
            resp = requests.get(
                "https://query.wikidata.org/sparql", params={"query": query, "format": "json"},
                headers={"User-Agent": "hse-genmodels-homework/0.1 (educational)"}, timeout=90,
            )
            resp.raise_for_status()
            return [
                {"qid": b["item"]["value"].rsplit("/", 1)[-1], "label": b["label"]["value"], "links": int(b["links"]["value"])}
                for b in resp.json()["results"]["bindings"]
            ]
        except Exception as e:  # сервер режет запросы дольше 60 секунд и иногда рвёт соединение
            print(f"  попытка {attempt + 1}: {str(e)[:100]}")
            time.sleep(10 * (attempt + 1))
    return []


# Запросы по одному типу/профессии: так каждый укладывается в 60-секундный лимит сервера.
# Ответы кешируются в файл; если кеш есть, Wikidata не опрашиваем (удалите файл, чтобы собрать заново).
WD_CACHE = Path("wikidata_objects.json")
if WD_CACHE.exists():
    wd_raw = json.loads(WD_CACHE.read_text(encoding="utf-8"))
else:
    wd_raw = {}
    for category, (kind, qids, country, min_links) in tqdm(WIKIDATA.items(), desc="wikidata"):
        for qid in qids:
            rows = fetch_wikidata(build_query(kind, qid, country, min_links, limit=300))
            if rows:
                wd_raw[f"{category}|{qid}"] = rows
    WD_CACHE.write_text(json.dumps(wd_raw, ensure_ascii=False), encoding="utf-8")
print(f"Запросов в кеше: {len(wd_raw)} из {sum(len(v[1]) for v in WIKIDATA.values())}")

# %%
# Тип ошибки -> примеры. В каждый запрос попадают 4 случайных типа по 2 примера
FEW_SHOTS = {
    "слова слитно или раздельно": [
        ("бойцовскийклуб", "бойцовский клуб"),
        ("не уловимые мстители", "неуловимые мстители"),
        ("назадв будущее", "назад в будущее"),
    ],
    "искажённая транскрипция иностранных имён": [
        ("джони деп", "джонни депп"),
        ("мерлин монро", "мэрилин монро"),
        ("скарлет йохансон", "скарлетт йоханссон"),
        ("фреди меркури", "фредди меркьюри"),
    ],
    "безударные гласные, оглушение и озвончение согласных": [
        ("малчание ягнят", "молчание ягнят"),
        ("талстой лев николаевич", "толстой лев николаевич"),
        ("людвиг ван бетховин", "людвиг ван бетховен"),
        ("чехоф антон павлович", "чехов антон павлович"),
    ],
    "похожее по звучанию слово": [
        ("зеленая мила", "зеленая миля"),
        ("пиратки карибского моря", "пираты карибского моря"),
    ],
    "не то окончание, число или род": [
        ("мастер и маргариты", "мастер и маргарита"),
        ("преступления и наказание", "преступление и наказание"),
        ("мертвая душа", "мертвые души"),
        ("бесславный ублюдок", "бесславные ублюдки"),
    ],
    "иностранное имя целиком записано латиницей, как по-английски, часто с искажением": [
        ("tom hanks", "том хэнкс"),
        ("stevy wonder", "стиви уандер"),
        ("брюс willis", "брюс уиллис"),
        ("jim kerry", "джим керри"),
    ],
    "имя или название развалилось на похожие по звучанию русские слова": [
        ("кино ривз", "киану ривз"),
        ("мэт дей мон", "мэтт деймон"),
        ("шер лок холмс", "шерлок холмс"),
        ("гарри по тер", "гарри поттер"),
    ],
    "пропуск или вставка короткого слова": [
        ("алиса стране чудес", "алиса в стране чудес"),
        ("властелин колец и возвращение короля", "властелин колец возвращение короля"),
    ],
    "числа цифрами вместо слов": [
        ("терминатор 2 судный день", "терминатор два судный день"),
        ("11 друзей оушена", "одиннадцать друзей оушена"),
        ("звездные войны эпизод 4 новая надежда", "звездные войны эпизод четвертый новая надежда"),
        ("1984", "тысяча девятьсот восемьдесят четыре"),
    ],
}
FEW_SHOT_TEXTS = {normalize(t) for pairs in FEW_SHOTS.values() for pair in pairs for t in pair}
assert not FEW_SHOT_TEXTS & test_texts, "в few-shot попали эталоны из теста"

# %% [markdown]
# Приводим названия к виду эталонов: строчные, без пунктуации, числа словами, писатели в формате «фамилия имя отчество». То, что так не перевести (латиница, «2001 года», «1-е послание»), выкидываем. Объекты из тестовой выборки тоже убираем, чтобы модель не видела ответы заранее.

# %%
OBJECTS_PER_CATEGORY = 150


def number_to_words(match: re.Match) -> str:
    return num2words(int(match.group()), lang="ru").replace("одна тысяча", "тысяча")


def clean_label(label: str, category: str) -> str | None:
    label = re.sub(r"\s*\(.*?\)", "", label)
    # латиница, годы («2001 года» пришлось бы склонять), порядковые («1-е послание»), «007» и уточнения через запятую
    if re.search(r"[a-zA-Z]|\d+\s+год|\d+-|\b0\d|,", label):
        return None
    text = re.sub(r"\d+", number_to_words, normalize(label))
    words = text.split()
    if "фамилия имя отчество" in category and len(words) == 3:
        text = " ".join([words[2], words[0], words[1]])
    return text if 1 <= len(words) <= 8 else None


objects = pd.DataFrame(
    [{"category": key.split("|")[0], **row} for key, rows in wd_raw.items() for row in rows]
)
objects["output"] = [clean_label(l, c) for l, c in zip(objects["label"], objects["category"])]
objects = (
    objects.dropna(subset=["output"])
    .sort_values("links", ascending=False)
    .drop_duplicates("qid")  # человек с несколькими профессиями остаётся в самой «сильной» теме
    .drop_duplicates("output")
)
objects = objects[~objects["output"].isin(test_texts | FEW_SHOT_TEXTS)]
objects = objects.groupby("category").head(OBJECTS_PER_CATEGORY).reset_index(drop=True)
print(f"Объектов: {len(objects)}")
display(objects["category"].value_counts())
objects.groupby("category").head(2)[["category", "label", "output", "links"]]

# %% id="B9XY7vKUNQY4"
def format_shots(pairs) -> str:
    return "\n".join(json.dumps({"input": i, "output": o}, ensure_ascii=False) for i, o in pairs)


def make_prompt(batch: list[str]) -> str:
    error_types = random.sample(list(FEW_SHOTS), 4)
    shots = "\n\n".join(f"{t}:\n{format_shots(random.sample(FEW_SHOTS[t], 2))}" for t in error_types)
    items = "\n".join(f"{i}. {text}" for i, text in enumerate(batch, 1))
    return f"""Ты генерируешь обучающие данные для модели, которая исправляет ошибки распознавания речи (whisper-small) на русском языке.

Пользователь голосом произносит название фильма, книги или имя человека, а whisper записывает его с ошибками. Для каждого объекта из списка ниже напиши, как whisper мог бы его ошибочно распознать.

Правила:
- 1–3 ошибки на объект, иногда сильное искажение звучания. Whisper ошибается на слух, а не делает опечатки на клавиатуре: ошибочная запись должна звучать похоже на оригинал.
- input обязательно отличается от исходного текста.
- Строчные буквы, без знаков препинания. Латиница допустима, только если всё иностранное имя целиком записано по-английски (как "tom hanks"); никогда не смешивай латинские и русские буквы внутри слова.
- Используй разные типы ошибок, в первую очередь: {", ".join(error_types)}.

Примеры (input — запись whisper, output — оригинал):
{shots}

Объекты:
{items}

Верни только JSON-объект: {{"examples": [{{"id": 1, "input": "..."}}]}} — по одному элементу на каждый объект, id из списка."""


print(make_prompt(objects["output"].head(5).tolist()))  # посмотреть, как выглядит промпт

# %% id="bZe7-2rDNk5I"
MIXED_SCRIPT = r"\b(?=\w*[a-z])(?=\w*[а-я])\w+\b"  # латиница и кириллица внутри одного слова: «фоks», «тейлoр»
REQUEST_LOG = Path("llm_requests.jsonl")  # журнал всех запросов: модель, статус, токены, время
exhausted: set[str] = set()  # модели, у которых на сегодня кончился суточный лимит


def log_request(model: str, category: str, status: str, tokens: int, started: float) -> None:
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "category": category,
           "status": status, "tokens": tokens, "seconds": round(time.time() - started, 1)}
    with REQUEST_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def model_kwargs(model: str) -> dict:
    """Рассуждения тратят токены из того же лимита: у gpt-oss делаем их короткими, у qwen прячем из ответа."""
    if "gpt-oss" in model:
        return {"reasoning_effort": "low"}
    if "qwen" in model:
        return {"reasoning_format": "hidden"}
    return {}


def request_errors(batch: list[str], category: str, models: list[str] | None = None) -> list[dict]:
    """Ошибочные записи для пачки объектов; output — всегда объект из Wikidata.
    Модель с исчерпанным суточным лимитом выбывает, при других ошибках пробуем следующую."""
    prompt = make_prompt(batch)
    for model in [m for m in (models or LLMS) if m not in exhausted]:
        started = time.time()
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.9,
                response_format={"type": "json_object"},
                **model_kwargs(model),
            )
        except Exception as e:
            err = str(e)
            if "403" in err:  # Groq недоступен из РФ: без VPN все запросы дальше тоже упадут
                raise RuntimeError("Groq ответил 403 Access denied: проверьте VPN и перезапустите ячейку") from e
            if "per day" in err:  # суточный лимит запросов или токенов
                exhausted.add(model)
                status = "daily_limit"
                print(f"{model}: суточный лимит исчерпан")
            elif "429" in err:  # поминутный лимит
                status = "rate_limit"
                time.sleep(60)
            else:
                status = "error: " + err[:120]
            log_request(model, category, status, 0, started)
            continue
        tokens = resp.usage.total_tokens
        log_request(model, category, "ok", tokens, started)
        time.sleep(tokens / TPM * 60)  # укладываемся в лимит токенов в минуту
        items = json.loads(resp.choices[0].message.content).get("examples", [])
        return [
            {"input": x["input"], "output": batch[x["id"] - 1], "model": model}
            for x in items
            if isinstance(x.get("id"), int) and 1 <= x["id"] <= len(batch) and isinstance(x.get("input"), str)
        ]
    return []


# %% id="aDGoOXG7NzRN"
# Сравнение моделей на одном и том же списке объектов (одинаковый seed -> одинаковые few-shot)
from difflib import SequenceMatcher

trial_category = "имена и фамилии зарубежных актёров и актрис"
trial_batch = objects[objects["category"] == trial_category].sample(20, random_state=SEED)["output"].tolist()
summary, samples = [], {}
for model in LLMS:
    random.seed(SEED)
    d = pd.DataFrame(request_errors(trial_batch, trial_category, models=[model]), columns=["input", "output"])
    d["input"] = d["input"].map(normalize)
    samples[model] = d
    summary.append({
        "model": model,
        "ответов": len(d),
        "без ошибки": (d["input"] == d["output"]).sum(),
        "смешанная раскладка": d["input"].str.contains(MIXED_SCRIPT).sum(),
        # 1.0 — совпадает с оригиналом; слишком низкое значение — запись уже не похожа на объект
        "сходство с оригиналом": round(d.apply(lambda r: SequenceMatcher(None, r["input"], r["output"]).ratio(), axis=1).mean(), 2) if len(d) else None,
    })
display(pd.DataFrame(summary))
pd.concat({model: d.set_index("output")["input"] for model, d in samples.items()}, axis=1)

# %% [markdown]
# **Какую модель взять.** Лучшее соотношение цены и качества у **gpt-oss-120b с `reasoning_effort="low"`**: ошибки похожи на настоящие ошибки на слух («чарли чаплан», «шахрухан»), и токенов уходит немного. С `medium` не лучше, а дороже. Qwen и gpt-oss-20b — запасные на случай, если у 120b кончится суточный лимит. «Сходство с оригиналом» показывает, что модель вносит ошибку, а не заменяет объект другим.
#
# **Сбор.** Объекты идут пачками по 20, пары дописываются в `asr_pairs_wikidata.jsonl`. Если сбор прервался, перезапуск продолжит с оставшихся объектов.

# %% id="Fyp_fo1dcEWm"
BATCH_SIZE = 20
RAW_PATH = Path("asr_pairs_wikidata.jsonl")
GEMINI_PATH = Path("asr_pairs_raw.jsonl")  # 260 пар, собранных раньше gemini-3.5-flash / 3.8-flash (HW1_gemini.ipynb)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


done = {r["output"] for r in load_jsonl(RAW_PATH)}
pending = objects[~objects["output"].isin(done)]
batches = [
    (category, group["output"].tolist()[i : i + BATCH_SIZE])
    for category, group in pending.groupby("category", sort=False)
    for i in range(0, len(group), BATCH_SIZE)
]
print(f"Осталось объектов: {len(pending)} из {len(objects)}, запросов: {len(batches)}")

with RAW_PATH.open("a", encoding="utf-8") as f:
    for category, batch in tqdm(batches, desc="groq"):
        if len(exhausted) == len(LLMS):
            print("Суточные лимиты всех моделей исчерпаны: перезапустите ячейку завтра, сбор продолжится с того же места.")
            break
        for pair in request_errors(batch, category):
            f.write(json.dumps({**pair, "category": category}, ensure_ascii=False) + "\n")
        f.flush()

# %% [markdown]
# Сводка по запросам. Почти все ошибки в таблице — 403: во время сбора у меня слетал VPN, и Groq переставал отвечать. Я перезапускал ячейку сбора, она продолжала с того места, где остановилась, и в итоге пары есть для всех 1950 объектов.

# %%
requests_log = pd.read_json(REQUEST_LOG, lines=True)
display(pd.crosstab(requests_log["model"], requests_log["status"].str.split(":").str[0], margins=True))

raw = pd.DataFrame(load_jsonl(RAW_PATH))
print(f"Пар из Wikidata: {len(raw)}, объектов покрыто: {raw['output'].nunique()} из {len(objects)}")
raw["model"].value_counts()

# %% [markdown]
# Чистка: убираем пары без ошибки, дубликаты, слова со смешанной латиницей и кириллицей и пары, где модель дописала несуществующий номер («крестный отец 2» → «крестный отец»): они учили бы удалять числа. Тестовые эталоны не должны попасть в данные ни как ответ, ни как вход.
#
# Добавляем пары от Gemini и корректные пары «как есть» — четверть датасета: whisper часто распознаёт правильно, и модель должна учиться такой текст не трогать.

# %% id="XlLM-HIXiNbJ"
IDENTITY_SHARE = 0.25  # доля корректных пар в итоговом датасете

raw = pd.concat([pd.DataFrame(load_jsonl(RAW_PATH)), pd.DataFrame(load_jsonl(GEMINI_PATH))])
# generator — кто сделал input: LLM (первые пары Gemini записаны без поля model, это gemini-3.5-flash) или identity
raw["generator"] = raw["model"].fillna("gemini-3.5-flash")
pairs = raw.assign(input=raw["input"].map(normalize), output=raw["output"].map(normalize))
pairs = pairs[(pairs["input"] != pairs["output"]) & (pairs["input"] != "") & (pairs["output"] != "")]
pairs = pairs[~pairs["input"].str.contains(MIXED_SCRIPT) & ~pairs["output"].str.contains("[a-z]")]
pairs = pairs[~pairs["output"].isin(test_texts | FEW_SHOT_TEXTS)]
pairs = pairs[~pairs["input"].isin(test_texts)]  # иначе модель учится «исправлять» правильный ответ теста («алладин» -> «аладдин»)


def numbers_kept(row) -> bool:
    """Каждое число из input должно быть в output словами: иначе пара учит удалять число («крестный отец 2» → «крестный отец»)."""
    return all(number_to_words(m) in row["output"] for m in re.finditer(r"\d+", row["input"]))


pairs = pairs[pairs.apply(numbers_kept, axis=1)]
pairs = pairs.drop_duplicates(["input", "output"])

n_identity = round(len(pairs) * IDENTITY_SHARE / (1 - IDENTITY_SHARE))
unique_objects = pairs.drop_duplicates("output")
identity = unique_objects.sample(min(n_identity, len(unique_objects)), random_state=SEED).assign(input=lambda d: d["output"], generator="identity")

dataset = pd.concat([pairs, identity]).sample(frac=1, random_state=SEED)[["input", "output", "category", "generator"]]
dataset.to_csv("asr_correction_dataset.csv", index=False)
print(f"Сырых пар: {len(raw)}, с ошибкой после чистки: {len(pairs)}, корректных: {len(identity)}, итого: {len(dataset)}")
display(dataset["generator"].value_counts())
dataset.head(10)

# %% [markdown]
# Загружаем на HuggingFace с разбиением train/validation (90/10). Колонка `generator` показывает, откуда `input`: `openai/gpt-oss-120b`, `gemini-*` или `identity` — корректная пара без ошибки.

# %%
from datasets import Dataset, DatasetDict
from huggingface_hub import whoami

HF_REPO = f"{whoami(token=os.environ['HF_TOKEN'])['name']}/whisper-ru-asr-correction"

split = Dataset.from_pandas(dataset, preserve_index=False).train_test_split(test_size=0.1, seed=SEED)
hf_dataset = DatasetDict(train=split["train"], validation=split["test"])
hf_dataset.push_to_hub(HF_REPO, token=os.environ["HF_TOKEN"])
print(f"https://huggingface.co/datasets/{HF_REPO}")
hf_dataset

# %% [markdown] id="tg9OoCu1iPkG"
# ## Шаг 4 (2 балла)
#
# Дообучите модель выше или любую другую модель, которая вам нравится, на собранных данных и протестируйте ее на нескольких ошибочно распознанных whisper-small моделью аудио.
#
# Для оценки качества результата выведите на экран 10 текстов с предыдущего шага и их исправления с помощью модели.
#
# - Вы можете воспользовать структурой, предложенной в ячейке ниже, а можете написать код по-своему.

# %% [markdown]
# Дообучаем ту же `UrukHan/t5-russian-spell` из шага 2 с тем же префиксом `Spell correct: `. Датасет берём с HuggingFace, он уже разбит на `train` и `validation`. После каждой эпохи считаем WER на `validation` и оставляем лучшую эпоху; тестовые аудио для этого не используем, они для шага 5. Обучение собрано в функцию `finetune_seq2seq`, чтобы переиспользовать её в шаге 6.

# %% id="NrE_Ono2OK_J"
import gc
from functools import partial

import jiwer
import matplotlib.pyplot as plt
import numpy as np
from datasets import Dataset, DatasetDict, load_dataset
from IPython.display import display
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    PrinterCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
)


# %%
DATASET_REPO = "vovazinev/whisper-ru-asr-correction"
asr_dataset = load_dataset(DATASET_REPO)
asr_dataset

# %% [markdown]
# **Параметры обучения.** Их и меняем в экспериментах шага 6.

# %%
TRAIN_PARAMS = dict(
    num_train_epochs=20,  # максимум эпох
    learning_rate=3e-4,
    per_device_train_batch_size=32,
    weight_decay=0.01,
    warmup_steps=0.05,  # первые 5% шагов learning rate плавно растёт от нуля
)
PATIENCE = 5  # останавливаемся, если WER на validation не улучшался столько эпох подряд
N_EPOCH_EXAMPLES = 10  # сколько примеров с ошибками из validation показывать по эпохам
FINETUNE_SAVE_DIR = "models/t5-russian-spell-asr"  # куда сохранить лучшую дообученную модель


# %% [markdown]
# **Метрика и мониторинг.** WER считаем после нормализации: регистр и пунктуация ошибкой не считаются. Во время обучения видны прогресс, графики loss и WER, а после — таблица с исправлениями одних и тех же примеров по эпохам.

# %% id="3AdSsx1SgAXr"
def wer(predictions: list[str], references: list[str]) -> float:
    return jiwer.wer([normalize(r) for r in references], [normalize(p) for p in predictions])


class TrainingMonitor(TrainerCallback):
    def __init__(self, no_fix_wer: float):
        self.no_fix_wer = no_fix_wer  # WER, если ничего не исправлять
        self.start_wer = None  # WER модели до дообучения (эпоха 0)
        self.bar = None
        self.fig, (self.ax_loss, self.ax_wer) = plt.subplots(1, 2, figsize=(12, 4))
        plt.close(self.fig)  # рисуем через display_id, чтобы обновлять картинку на месте
        self.handle = display(self.fig, display_id=True)

    def on_train_begin(self, args, state, control, **kwargs):
        self.bar = tqdm(total=state.max_steps, desc="обучение")

    def on_step_end(self, args, state, control, **kwargs):
        self.bar.update(1)

    def on_train_end(self, args, state, control, **kwargs):
        self.bar.close()

    def on_log(self, args, state, control, logs=None, **kwargs):
        train = [(h["step"], h["loss"]) for h in state.log_history if "loss" in h]
        evals = [(h["epoch"], h["eval_wer"]) for h in state.log_history if "eval_wer" in h]
        if self.start_wer is not None:
            evals.insert(0, (0, self.start_wer))
        if self.bar is not None and train and evals:
            self.bar.set_postfix(loss=f"{train[-1][1]:.3f}", val_wer=f"{evals[-1][1]:.3f}")
        self.draw(train, evals)

    def draw(self, train, evals):
        self.ax_loss.clear()
        self.ax_loss.set(title="loss на train", xlabel="шаг")
        if train:
            self.ax_loss.plot(*zip(*train))

        self.ax_wer.clear()
        self.ax_wer.set(title="WER на validation", xlabel="эпоха")
        self.ax_wer.axhline(self.no_fix_wer, color="gray", linestyle="--", label="без исправления")
        if evals:
            self.ax_wer.plot(*zip(*evals), marker="o", label="дообучаемая модель")
        self.ax_wer.legend()
        if self.handle is not None:  # вне ноутбука display ничего не возвращает
            self.handle.update(self.fig)


class EpochExamples(TrainerCallback):
    def __init__(self, examples: pd.DataFrame, tokenizer, prefix: str):
        self.table = examples[["input", "output"]].reset_index(drop=True)
        self.tokenizer, self.prefix = tokenizer, prefix

    def on_evaluate(self, args, state, control, model=None, **kwargs):
        was_training = model.training
        model.eval()
        epoch = round(state.epoch or 0)
        self.table[f"эпоха {epoch}"] = spell_correct(self.table["input"].tolist(), model=model,
                                                     tokenizer=self.tokenizer, prefix=self.prefix)
        model.train(was_training)


# %% [markdown]
# **Функция дообучения.** Кроме переданных параметров: оценка после каждой эпохи, загрузка лучшей по WER эпохи в конце и ранняя остановка.

# %%
def finetune_seq2seq(model_name: str, dataset, save_dir: str, train_params: dict, patience: int,
                     prefix: str = "", n_examples: int = 10, max_length: int = 64, lora_config=None):
    """Возвращает лучшую по WER на validation модель, её токенизатор, таблицу WER по эпохам
    и таблицу исправлений n_examples примеров из validation по эпохам.
    С lora_config учатся только добавочные матрицы LoRA, а веса модели заморожены."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # с LoRA веса заморожены, поэтому храним их в bf16
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.bfloat16 if lora_config else None)
    if lora_config is not None:
        model = get_peft_model(model, lora_config)
        # словарь не меняем, эмбеддинги в чекпоинт не нужны (иначе peft при сохранении ходит на HuggingFace)
        model.save_pretrained = partial(model.save_pretrained, save_embedding_layers=False)
        model.print_trainable_parameters()

    def tokenize(batch):
        enc = tokenizer([prefix + t for t in batch["input"]], max_length=max_length, truncation=True)
        # ответ без служебных токенов и с </s> в конце: токенизатор SAGE сам его не ставит
        labels = tokenizer(text_target=batch["output"], add_special_tokens=False)["input_ids"]
        enc["labels"] = [ids[: max_length - 1] + [tokenizer.eos_token_id] for ids in labels]
        return enc

    def compute_metrics(eval_pred):
        preds, labels = (np.where(x != -100, x, tokenizer.pad_token_id) for x in (eval_pred.predictions, eval_pred.label_ids))
        decode = lambda ids: tokenizer.batch_decode(ids, skip_special_tokens=True)
        return {"wer": wer(decode(preds), decode(labels))}

    args = Seq2SeqTrainingArguments(
        output_dir=save_dir,
        **train_params,
        per_device_eval_batch_size=32,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,  # в конце загружаем эпоху с лучшим WER на validation
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,  # для WER модель генерирует текст на validation
        generation_max_length=max_length,
        logging_steps=10,
        bf16=torch.cuda.is_available(),
        disable_tqdm=True,  # стандартный прогресс заменяет TrainingMonitor
        report_to="none",
        seed=SEED,
        label_names=["labels"],  # у LoRA-обёртки трейнер сам не находит колонку с ответами
    )
    validation = dataset["validation"].to_pandas()
    monitor = TrainingMonitor(no_fix_wer=wer(validation["input"], validation["output"]))
    with_errors = validation[validation["input"] != validation["output"]]
    examples = EpochExamples(with_errors.sample(n_examples, random_state=SEED), tokenizer, prefix)
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=dataset["train"].map(tokenize, batched=True, remove_columns=dataset["train"].column_names),
        eval_dataset=dataset["validation"].map(tokenize, batched=True, remove_columns=dataset["validation"].column_names),
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[monitor, examples, EarlyStoppingCallback(early_stopping_patience=patience)],
    )
    trainer.remove_callback(PrinterCallback)  # иначе каждый лог печатается текстом

    monitor.start_wer = trainer.evaluate()["eval_wer"]
    trainer.train()
    trainer.save_model(save_dir)

    history = [{"epoch": 0, "eval_wer": monitor.start_wer}]
    history += [{"epoch": h["epoch"], "eval_wer": h["eval_wer"]} for h in trainer.state.log_history if "eval_wer" in h]
    best_model = trainer.model.eval()
    del trainer  # освобождаем видеопамять
    gc.collect()
    torch.cuda.empty_cache()
    return best_model, tokenizer, pd.DataFrame(history), examples.table


# %% [markdown]
# **Обучение.** На графике WER серая линия — без исправления, точка на эпохе 0 — модель до дообучения.

# %%
finetuned_model, finetuned_tokenizer, finetune_history, finetune_examples = finetune_seq2seq(
    SPELL_MODEL_NAME, asr_dataset, FINETUNE_SAVE_DIR, TRAIN_PARAMS, PATIENCE, prefix=SPELL_PREFIX,
    n_examples=N_EPOCH_EXAMPLES,
)
finetune_history

# %% [markdown]
# Как менялись исправления одних и тех же примеров из validation: `input` — запись с ошибкой, `output` — правильный ответ, дальше — ответ модели после каждой эпохи (эпоха 0 — до дообучения).

# %%
finetune_examples

# %% [markdown] id="rnPx1UTMf6lQ"
# Применяем дообученную модель к тем же 10 записям whisper из шагов 1 и 2. Модель училась на текстах без регистра и пунктуации, поэтому вывод whisper сначала нормализуем.

# %% id="-uVrL7hHgr-8"
sample["t5_finetuned"] = spell_correct(
    sample["whisper"].map(normalize).tolist(), model=finetuned_model, tokenizer=finetuned_tokenizer
)
sample[["whisper", "t5_spell", "t5_finetuned"]]

# %% [markdown] id="5tnKOwwAjNsF"
# ## Шаг 5 (1 балл)
#
# Время считать метрики и возвращаться к дообучению модели по необходимости. В этом шаге мы оцениваем только выполнение задания, а не значения метрик.
#
# a) [Здесь](https://disk.yandex.ru/d/SPJU3lCt_cMDcw) лежат правильные ответы почти на все аудио - считайте метрики только для аудио, для которых мы дали вам ответы. Посчитайте [WER](https://docs.pytorch.org/torcheval/main/generated/torcheval.metrics.WordErrorRate.html) для модели whisper-small.
#
# б) Посчитайте WER для whisper-small + исправление опечаток предобученной моделью (модель выберите самостоятельно!)
#
# в) Посчитайте WER для whisper-small + дообученная Вами модель (данные для дообучения и модель выберите самостоятельно!)

# %% [markdown]
# Тестовая выборка — 96 записей, для которых есть эталон. `test_wer` исправляет вывод whisper моделью и считает WER; без модели — WER самого whisper. Предобученной T5 подаём вывод whisper как есть (так она исправляет лучше), дообученной — нормализованный, как при обучении.

# %% id="8Ik_jNo2jNzC"
test = df.merge(refs[["url", "text"]], on="url")[["whisper", "text"]]
print(f"Тестовых записей: {len(test)}")


def test_wer(test: pd.DataFrame, model=None, tokenizer=None, normalize_input: bool = False,
             prefix: str = SPELL_PREFIX) -> pd.Series:
    """Печатает WER на тестовой выборке и возвращает исправленные тексты."""
    texts = test["whisper"].map(normalize) if normalize_input else test["whisper"]
    preds = texts.tolist() if model is None else spell_correct(texts.tolist(), model=model, tokenizer=tokenizer, prefix=prefix)
    print(f"WER: {wer(preds, test['text'].tolist()):.3f}")
    return pd.Series(preds, index=test.index)


# %% [markdown]
# а) whisper-small без исправления

# %%
test["whisper_only"] = test_wer(test)

# %% [markdown]
# б) whisper-small + предобученная `UrukHan/t5-russian-spell`

# %%
test["pretrained"] = test_wer(test, spell_model, spell_tokenizer)

# %% [markdown]
# в) whisper-small + дообученная на нашем датасете

# %%
test["finetuned"] = test_wer(test, finetuned_model, finetuned_tokenizer, normalize_input=True)

# %% [markdown]
# Записи, где дообученная модель изменила текст whisper (всё приведено к нормализованному виду):

# %%
changed = test.assign(**{c: test[c].map(normalize) for c in ["whisper", "pretrained", "finetuned"]})
changed = changed[changed["whisper"] != changed["finetuned"]]
print(f"исправила верно: {(changed['finetuned'] == changed['text']).sum()}, "
      f"испортила верную запись whisper: {(changed['whisper'] == changed['text']).sum()}, изменений всего: {len(changed)}")
changed[["whisper", "pretrained", "finetuned", "text"]].map(lambda t: t[:60])

# %% [markdown] id="_sUQNgLjj4lQ"
# ## Шаг 6 (2.5 балла)
#
# В этом шаге предлагаем вам провести максимум рисерча и экспериментов для наиболее качественного решения задачи (в бесплатном google colab, без привлечения дополнительных мощностей)
#
# * Поищите предобученные модели, применение которых для задачи speech-to-text дает меньше опечаток (меньше WER)
#
# * Протестируйте несколько spell-correction моделей и сделайте выводы какая из них лучше (с точки зрения WER)
#
# * Возьмите лучшую из найденных моделей и попытайтесь улучшить ее через шаг 4, как делали ранее. Попробуйте немного изменить обучение в шаге 4, чтобы добиться еще более хороших результатов (изменить данные/гиперпараметры и т.п.) и проведите соответствующий эксперимент. Объясните почему ваша модификация шага 4 теоретически может улучшить результаты и сделайте выводы о том, получилось ли улучшить качество (если нет, то предположите почему).

# %%

# %% [markdown]
# ### Эксперимент 1: меньший learning rate
#
# В шаге 4 модель «раскачивало»: WER на validation скакал от эпохи к эпохе, а одна и та же фраза то исправлялась, то снова ломалась («300 спартанцев» → «двести спартанцев» → «триста спартанцев» → «300 спартанцев»). Похоже на слишком большой шаг обучения, поэтому пробуем learning rate в 3 раза меньше: 1e-4 вместо 3e-4.

# %% id="W1oi72ysj9ao"
LOW_LR_PARAMS = {**TRAIN_PARAMS, "learning_rate": 1e-4}
LOW_LR_PATIENCE = 3
LOW_LR_SAVE_DIR = "models/t5-russian-spell-asr-lr1e-4"

low_lr_model, low_lr_tokenizer, low_lr_history, low_lr_examples = finetune_seq2seq(
    SPELL_MODEL_NAME, asr_dataset, LOW_LR_SAVE_DIR, LOW_LR_PARAMS, LOW_LR_PATIENCE, prefix=SPELL_PREFIX,
    n_examples=N_EPOCH_EXAMPLES,
)
low_lr_history

# %% [markdown]
# Те же примеры из validation по эпохам — проверяем, перестала ли модель перескакивать между вариантами:

# %%
low_lr_examples

# %% [markdown]
# WER на тестовых аудио (для сравнения: whisper 0.378, предобученная T5 0.365, дообученная в шаге 4 0.374):

# %%
test["finetuned_low_lr"] = test_wer(test, low_lr_model, low_lr_tokenizer, normalize_input=True)

# %% [markdown]
# ### Другие модели исправления ошибок
#
# Проверяем на тесте готовые модели без дообучения и берём лучшую:
#
# - [`bond005/ruT5-ASR`](https://huggingface.co/bond005/ruT5-ASR) — ruT5-base, дообученная исправлять именно ошибки распознавания речи;
# - [`ai-forever/sage-fredt5-distilled-95m`](https://huggingface.co/ai-forever/sage-fredt5-distilled-95m) — маленький корректор опечаток SAGE от Сбера;
# - [`ai-forever/sage-fredt5-large`](https://huggingface.co/ai-forever/sage-fredt5-large) — большая версия SAGE (~820M), лучше знает слова и имена.
#
# Каждую пробуем на выводе whisper как есть и на нормализованном.

# %%
CANDIDATES = [
    "bond005/ruT5-ASR",
    "ai-forever/sage-fredt5-distilled-95m",
    "ai-forever/sage-fredt5-large",
]

candidate_results = []
for name in CANDIDATES:
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name).to(device).eval()
    for normalize_input in (False, True):
        print(f"{name}, вход {'нормализованный' if normalize_input else 'как есть'}:", end=" ")
        texts = (test["whisper"].map(normalize) if normalize_input else test["whisper"]).tolist()
        preds = spell_correct(texts, model=model, tokenizer=tokenizer, prefix="")
        score = wer(preds, test["text"].tolist())
        print(f"WER {score:.3f}")
        candidate_results.append({"model": name, "normalized_input": normalize_input, "wer": score})
    del model  # освобождаем видеопамять перед следующей моделью
    gc.collect()
    torch.cuda.empty_cache()

pd.DataFrame(candidate_results).sort_values("wer")

# %% [markdown]
# Лучшая без дообучения — `sage-fredt5-large`: WER 0.330 против 0.365 у T5, причём на выводе whisper как есть (на нормализованном 0.352).
#
# ### Эксперимент 2: SAGE-large, LoRA и датасет с регистром
#
# SAGE училась на обычном тексте, и заглавная буква подсказывает ей имя собственное, а наш датасет нормализован. Восстанавливаем регистр без новых запросов к LLM: в ответе — написание из Wikidata («Криминальное чтиво»), а вход оформляем как вывод whisper — регистр по образцу ответа, иногда всё строчными и точка в конце, в тех же долях, что у whisper на наших аудио.

# %%
whisper_texts = df["whisper"].str.strip()
WHISPER_STYLE = dict(
    all_lower=(whisper_texts == whisper_texts.str.lower()).mean(),  # доля записей целиком строчными
    period=whisper_texts.str.endswith(".").mean(),  # доля записей с точкой в конце
)
print({k: round(v, 2) for k, v in WHISPER_STYLE.items()})

label_by_output = dict(zip(objects["output"], objects["label"]))
PERSON_CATEGORIES = {category for category, (kind, *_) in WIKIDATA.items() if kind == "human"}
style_rng = random.Random(SEED)


def restore_case(text: str, category: str) -> str:
    label = label_by_output.get(text)
    words = text.split()
    if label is not None:  # объект из Wikidata: берём написание слов из названия
        cased = {normalize(w): w for w in re.findall(r"\w+", label)}
        return " ".join(cased.get(w, w) for w in words)
    if category in PERSON_CATEGORIES:
        return " ".join(w.capitalize() for w in words)
    return " ".join([words[0].capitalize(), *words[1:]])


def whisper_style(text: str, cased_target: str) -> str:
    words, target_words = text.split(), cased_target.split()
    if style_rng.random() >= WHISPER_STYLE["all_lower"]:
        if len(words) == len(target_words):  # заглавные там же, где в правильном ответе
            words = [w.capitalize() if t[0].isupper() else w for w, t in zip(words, target_words)]
        else:
            words[0] = words[0].capitalize()
    styled = " ".join(words)
    return styled + "." if style_rng.random() < WHISPER_STYLE["period"] else styled


def to_cased(split) -> Dataset:
    d = split.to_pandas()
    d["output"] = [restore_case(o, c) for o, c in zip(d["output"], d["category"])]
    d["input"] = [whisper_style(i, o) for i, o in zip(d["input"], d["output"])]
    return Dataset.from_pandas(d, preserve_index=False)


cased_dataset = DatasetDict({name: to_cased(split) for name, split in asr_dataset.items()})
cased_dataset["train"].to_pandas().sample(12, random_state=SEED)[["input", "output", "generator"]]

# %% [markdown]
# **LoRA.** Полностью дообучить 820M параметров на нашей видеокарте не выйдет, поэтому учим только небольшие добавочные матрицы LoRA (~2% параметров), а остальные веса замораживаем. На 1800 примерах это ещё и защищает от переобучения.

# %%
SAGE_MODEL_NAME = "ai-forever/sage-fredt5-large"
SAGE_SAVE_DIR = "models/sage-fredt5-large-lora-asr"

# Отдельные имена, чтобы не перезаписать TRAIN_PARAMS и PATIENCE из шага 4
SAGE_PARAMS = dict(
    num_train_epochs=20,  # максимум эпох
    learning_rate=2e-4,
    per_device_train_batch_size=16,
    weight_decay=0.01,
    warmup_steps=0.05,  # первые 5% шагов learning rate плавно растёт от нуля
)
SAGE_PATIENCE = 2  # останавливаемся, если WER на validation не улучшался столько эпох подряд

SAGE_LORA = LoraConfig(
    task_type=TaskType.SEQ_2_SEQ_LM,
    r=16,  # ранг добавочных матриц
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo"],
)

sage_model, sage_tokenizer, sage_history, sage_examples = finetune_seq2seq(
    SAGE_MODEL_NAME, cased_dataset, SAGE_SAVE_DIR, SAGE_PARAMS, SAGE_PATIENCE,
    n_examples=N_EPOCH_EXAMPLES, lora_config=SAGE_LORA,
)
sage_history

# %%
sage_examples

# %% [markdown]
# Виктор Сойер :)

# %% [markdown]
# WER на тестовых аудио: вывод whisper подаём как есть, без нормализации (без дообучения у SAGE-large было 0.330):

# %%
test["sage_lora"] = test_wer(test, sage_model, sage_tokenizer, prefix="")

# %% [markdown]
# **Что получилось:** Метрика улучшилась: на тесте WER 0.270 против 0.330 у SAGE без дообучения. Но таблица примеров показывает, что обучение сломалось. Начиная с 3-й эпохи модель повторяет ответ («МатрицаМатрица», «Виктор Сойер Виктор Сойер»), с каждой эпохой повторов больше, и к 5-й эпохе WER на validation дошёл до 0.884. Ещё появились мусорные служебные токены («ВасяДуся», «<SC4>»). 3-я эпоха оказалась лучшей просто потому, что модель ещё не успела окончательно сломаться.
#
# Причина — техническая ошибка в подготовке правильных ответов. Токенизатор T5 сам ставит в конец ответа токен конца `</s>`, а токенизатор FRED-T5, на которой построена SAGE, — нет, зато добавляет служебный `<LM>` в начало. Модель ни разу не видела, где ответ заканчивается, и разучилась останавливаться. Я исправил это в `finetune_seq2seq`. Следующий прогон — с исправлением.

# %%
SAGE_FIXED_SAVE_DIR = "models/sage-fredt5-large-lora-asr-eos"

sage_fixed_model, sage_fixed_tokenizer, sage_fixed_history, sage_fixed_examples = finetune_seq2seq(
    SAGE_MODEL_NAME, cased_dataset, SAGE_FIXED_SAVE_DIR, SAGE_PARAMS, SAGE_PATIENCE,
    n_examples=N_EPOCH_EXAMPLES, lora_config=SAGE_LORA,
)
sage_fixed_history

# %%
sage_fixed_examples

# %% [markdown]
# WER на тестовых аудио после исправления (первый прогон: 0.270, SAGE без дообучения: 0.330):

# %%
test["sage_lora_fixed"] = test_wer(test, sage_fixed_model, sage_fixed_tokenizer, prefix="")

# %% [markdown]
# **Итог после исправления.** Обучение стало спокойным: WER на validation плавно снижался с 0.234 до 0.167 к 4-й эпохе, после двух эпох без улучшения сработала ранняя остановка. Повторов и мусорных токенов больше нет, модель исправляет «Джастин Триудо» → «Джастин Трюдо», «Матритса» → «Матрица», «Мария Юрьевна Шарапов» → «Шарапова». Ошибается она тоже стабильно, а не случайно: например, упорно режет «Райя» до «Рай».
#
# На тестовых аудио WER 0.243 — лучший результат во всей работе:
#
# | вариант | WER |
# |---|---|
# | whisper-small без исправления | 0.378 |
# | + предобученная T5 | 0.365 |
# | + дообученная T5 (шаг 4 / меньший learning rate) | 0.374 / 0.365 |
# | + SAGE-large без дообучения | 0.330 |
# | + SAGE-large с LoRA, первый прогон с ошибкой | 0.270 |
# | + SAGE-large с LoRA, после исправления | **0.243** |
#
# Главное, что сработало: взять более крупную модель, которая лучше знает имена и названия, и учить её на данных, похожих на настоящий вывод whisper (с регистром и точками), а не на нормализованном тексте.

# %% [markdown] id="0tRSGZWta6Ec"
# ## Дополнение к шагу 1: декодирование и его артефакты (0.5 балла)
#
# Эти два эксперимента — про саму модель whisper-small «как есть», без spell-correction и без дообучения (они будут в следующих шагах). Здесь нас интересует не качество распознавания само по себе, а то, как устроена генерация токен за токеном.
#
# **а) Стратегия декодирования (0.25 балла)**
#
# Декодер whisper-small — авторегрессионный трансформер: он порождает расшифровку токен за токеном, ровно тем же механизмом, что и языковые модели с лекции. Только префикс здесь не текстовый, а представление аудио. При этом то, какой токен окажется выбран на каждом шаге, определяется не только весами модели, но и стратегией декодирования.
#
# Сравните на одной и той же выборке аудио несколько режимов генерации и посчитайте WER для каждого (эталонные расшифровки — тот же файл с ответами, что и в шаге 5; здесь мы просто используем его раньше по ходу задания):
#
# - жадное декодирование: num_beams=1, do_sample=False
# - лучевой поиск: num_beams=5 (попробуйте и другие значения)
# - сэмплирование с температурой: do_sample=True и temperature из, например, [0.2, 0.7, 1.0]
#
# Все эти параметры передаются в model.generate(...).
#
# Сделайте выводы:
#
# - какой режим дал наименьший WER и почему
# что происходит с качеством при росте температуры
# почему для распознавания речи температура ведёт себя не так, как для свободной генерации текста, где разнообразие ответа часто является плюсом
#
# **б) Галлюцинации модели (0.25 балла)**
#
# Whisper известен тем, что на тишине, шуме или музыке без речи уверенно выдаёт связный и грамматически правильный, но полностью выдуманный текст.
#
# Найдите в датасете хотя бы один такой пример — либо сконструируйте его сами, подав на вход несколько секунд тишины или шума
#
# Приведите расшифровку, которую выдала модель
#
# Объясните, почему авторегрессионная модель в этой ситуации порождает правдоподобный текст, а не отказывается отвечать. Что именно она оптимизирует на каждом шаге генерации?
# Предложите способ отлавливать такие случаи автоматически.

# %% [markdown]
# ### а) Стратегии декодирования
#
# Прогоняем те же 96 тестовых записей через whisper-small с разными настройками `generate` и считаем WER без исправления. Ответ ограничиваем 64 токенами (наши записи — короткие названия), для сэмплирования фиксируем seed.

# %%
# модели из шагов 4–6 дальше не нужны на видеокарте
for name in ["sage_model", "sage_fixed_model", "finetuned_model", "low_lr_model", "spell_model"]:
    if name in globals():
        globals()[name].cpu()
gc.collect()
torch.cuda.empty_cache()

# %% id="bonus_decoding_hallucinations"
DECODING_CONFIGS = {
    "greedy": dict(num_beams=1, do_sample=False),
    "beam_3": dict(num_beams=3, do_sample=False),
    "beam_5": dict(num_beams=5, do_sample=False),
    "beam_10": dict(num_beams=10, do_sample=False),
    "sample_t0.2": dict(do_sample=True, temperature=0.2),
    "sample_t0.7": dict(do_sample=True, temperature=0.7),
    "sample_t1.0": dict(do_sample=True, temperature=1.0),
}
MAX_NEW_TOKENS = 64

asr_model.to(device)
bonus = df.reset_index().merge(refs[["url", "text"]], on="url")  # index — номер записи, чтобы взять её аудио
bonus_audios = [audios[i] for i in bonus["index"]]

decoding_results = {}
for name, config in DECODING_CONFIGS.items():
    torch.manual_seed(SEED)
    # при лучевом поиске уменьшаем батч, чтобы хватило видеопамяти
    batch_size = max(1, 16 // config.get("num_beams", 1))
    decoding_results[name] = transcribe(bonus_audios, batch_size=batch_size, max_new_tokens=MAX_NEW_TOKENS, **config)


# %%
decoding_wer = pd.Series({name: wer(preds, bonus["text"].tolist()) for name, preds in decoding_results.items()})
decoding_wer.round(3).to_frame("WER")

# %% [markdown]
# Записи, где сэмплирование с температурой 1.0 расшифровало иначе, чем жадное декодирование:

# %%
decoding_table = pd.DataFrame(decoding_results).assign(эталон=bonus["text"])
decoding_table.loc[decoding_table["greedy"] != decoding_table["sample_t1.0"],
                   ["greedy", "beam_5", "beam_10", "sample_t0.2", "sample_t0.7", "sample_t1.0", "эталон"]].head(12)

# %% [markdown]
# **Выводы по декодированию.**
#
# | режим | WER |
# |---|---|
# | жадное | 0.378 |
# | лучевой поиск, 3 / 5 / 10 лучей | 0.335 / **0.326** / 0.330 |
# | сэмплирование, t = 0.2 / 0.7 / 1.0 | 0.378 / 0.457 / 0.643 |
#
# Лучше всего лучевой поиск на 5 лучей: WER 0.326 против 0.378 у жадного — почти столько же, сколько дало исправление ошибок SAGE без дообучения. Жадное декодирование на каждом шаге фиксирует самый вероятный токен и уже не может передумать. Лучевой поиск держит несколько вариантов и выбирает лучший целиком, поэтому на спорных местах выигрывает: «Ralf finds» → «Ralph Fiennes», «Непть» → «Нефть». Больше 5 лучей уже не помогает: хорошие варианты и так попадают в пять лучших.
#
# С температурой всё наоборот. При 0.2 распределение почти такое же острое, как при жадном выборе, и ответы совпадают. Дальше модель начинает брать маловероятные токены, и текст разваливается: «Брайан Адамс» → «Девушка, бреди надумас», «Мохаммед Али» → «Московский». В свободной генерации разнообразие полезно, потому что хороших продолжений много. У распознавания правильный ответ один — то, что сказано в аудио, и любое «разнообразие» — это отклонение от него. К тому же случайно выбранный неверный токен становится контекстом для следующих, и ошибка тянет за собой остальной текст.

# %% [markdown]
# ### б) Галлюцинации
#
# Записей без речи в датасете нет: во всех 100 есть речь. Но одна запись сломала декодер — на «эмма стоун» whisper выдал «Мммммм…» на сотни символов. Поэтому смотрим на неё и на искусственные сигналы: 5 секунд тишины и белый шум разной громкости, для каждой громкости — три разные реализации шума (разный seed). Каждый сигнал расшифровываем дважды: с языком, заданным как русский, и с автоопределением языка.
#
# Для каждого сигнала считаем два признака, по которым сам Whisper отбрасывает галлюцинации:
#
# - `no_speech_prob` — вероятность, что на первом шаге модель выберет служебный токен `<|nocaptions|>` («речи нет»). Когда мы жёстко задаём язык, whisper этот сигнал игнорирует, поэтому считаем его отдельно;
# - `compression_ratio` — во сколько раз текст сжимается gzip: у зацикленных повторов он очень большой.

# %%
import zlib

NOCAPTIONS_ID = processor.tokenizer.convert_tokens_to_ids("<|nocaptions|>")
START_ID = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")


@torch.inference_mode()
def no_speech_probs(waves: list[torch.Tensor], batch_size: int = 16) -> list[float]:
    probs = []
    for i in range(0, len(waves), batch_size):
        batch = [w.numpy() for w in waves[i : i + batch_size]]
        features = processor(batch, sampling_rate=TARGET_SR, return_tensors="pt").input_features.to(device)
        start = torch.full((len(batch), 1), START_ID, device=device)
        logits = asr_model(input_features=features, decoder_input_ids=start).logits[:, -1]
        probs.extend(logits.softmax(-1)[:, NOCAPTIONS_ID].tolist())
    return probs


def compression_ratio(text: str) -> float:
    data = text.encode()
    return len(data) / len(zlib.compress(data)) if data else 0.0


SECONDS = 5
signals = {"тишина": torch.zeros(TARGET_SR * SECONDS)}
for amplitude in [0.003, 0.01, 0.03, 0.1]:
    for seed in range(3):
        noise = torch.randn(TARGET_SR * SECONDS, generator=torch.Generator().manual_seed(seed))
        signals[f"шум {amplitude}, seed {seed}"] = noise * amplitude
emma = bonus.loc[bonus["text"] == "эмма стоун", "index"].item()
signals["запись «эмма стоун»"] = audios[emma]

waves = list(signals.values())
hallucinations = pd.DataFrame({
    "язык русский": transcribe(waves, max_new_tokens=MAX_NEW_TOKENS),
    "язык сам": transcribe(waves, language=None, max_new_tokens=MAX_NEW_TOKENS),
    "no_speech_prob": no_speech_probs(waves),
}, index=list(signals))
hallucinations["compression_ratio"] = hallucinations["язык русский"].map(compression_ratio)
hallucinations.round(2)

# %% [markdown]
# **Детектор.** Помечаем расшифровку как подозрительную, если `no_speech_prob > 0.60` или `compression_ratio > 2.4` — это пороги из оригинального `whisper.transcribe`. Проверяем его на сигналах выше и на всех 100 записях датасета (расшифровки из шага 1, без ограничения длины): хорошо, если он ловит тишину, шум и «мммм…», но не трогает нормальные записи.

# %%
NO_SPEECH_THRESHOLD = 0.60
COMPRESSION_THRESHOLD = 2.4


def looks_hallucinated(no_speech_prob: float, text: str) -> bool:
    return no_speech_prob > NO_SPEECH_THRESHOLD or compression_ratio(text) > COMPRESSION_THRESHOLD


hallucinations["детектор"] = [
    looks_hallucinated(p, t) for p, t in zip(hallucinations["no_speech_prob"], hallucinations["язык русский"])
]
print(f"Искусственные сигналы: помечено {hallucinations['детектор'].sum()} из {len(hallucinations)}")

dataset_check = df[["whisper"]].assign(no_speech_prob=no_speech_probs(audios))
dataset_check["compression_ratio"] = dataset_check["whisper"].map(compression_ratio)
dataset_check["детектор"] = [
    looks_hallucinated(p, t) for p, t in zip(dataset_check["no_speech_prob"], dataset_check["whisper"])
]
print(f"Записи датасета: помечено {dataset_check['детектор'].sum()} из {len(dataset_check)}")
dataset_check[dataset_check["детектор"]].assign(whisper=lambda d: d["whisper"].str[:60]).round(2)

# %% [markdown]
# **Выводы по галлюцинациям.**
#
# **Что выдала модель.** На 5 секундах тишины с русским языком — «Редактор субтитров Н.Новикова Корректор А.Егорова». Это титры из видео, на которых учился Whisper: в конце роликов, где уже тихо, часто стоят именно такие строки. Если язык не задан, на тишине модель пишет английское «you», а на шуме — бесконечные грузинские «ლლლლ…». На реальной записи «эмма стоун» декодер зациклился и выдал «Мммммм…».
#
# **Шум разный — ответ одинаковый.** Все 12 вариантов шума (4 громкости × 3 seed) дали одно и то же слово «Смешка». Громкость не важна, потому что Whisper нормирует спектрограмму относительно её максимума. А у белого шума с любым seed в среднем одинаковый ровный спектр, так что энкодер видит практически одну и ту же картинку и декодер пишет один и тот же текст.
#
# **Почему модель не отказывается отвечать.** На каждом шаге декодер выбирает токен с наибольшей вероятностью *при условии* уже написанного текста и аудио, то есть максимизирует правдоподобие. Вероятности всегда в сумме дают 1, какой-то токен всегда побеждает. Вариант «здесь ничего нет» у Whisper есть — служебный токен `<|nocaptions|>`, и на тишине его вероятность 0.94. Но мы сами задали язык и задачу, то есть заставили модель начать расшифровку, и этот выход оказался закрыт. Когда в аудио нет информации, остаётся только то, что модель выучила как языковая модель: самый вероятный «текст тишины» в её обучающих данных — титры. Для данных это правильный ответ, для реальности — выдумка, и модель в ней уверена. Повторы вроде «мммм» и «ლლლლ» — другая сторона того же: раз токен уже написан, повторить его становится ещё вероятнее, а аудио эту петлю не разрывает.
#
# **Как ловить автоматически.** Два признака, как в самом Whisper:
#
# - `no_speech_prob` — вероятность `<|nocaptions|>` на первом шаге: на тишине 0.94, на шуме 0.81–0.86, на записях с речью обычно заметно ниже (у «эмма стоун» 0.32). Порог 0.6, как в оригинальном Whisper;
# - `compression_ratio` — насколько текст сжимается gzip: у нормальных расшифровок около 1, у зацикленных повторов в разы больше (у «Мммм…» 46.7). Порог 2.4.
#
# Детектор с этими двумя правилами пометил все 14 искусственных сигналов и 2 записи из 100: зацикленную «эмма стоун» и нормальную «Шон Бин», у которой `no_speech_prob` 0.61 — чуть выше порога. Так что стандартный порог 0.6 — только отправная точка, на реальных данных его стоит подбирать: здесь, например, 0.65 убирает ложное срабатывание и по-прежнему ловит тишину и шум. На практике к этому стоит добавить детектор речи (VAD) перед распознаванием, чтобы тишина и шум вообще не попадали в Whisper.

# %%
