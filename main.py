from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import re

sentiment_analyzer = pipeline("sentiment-analysis", model="blanchefort/rubert-base-cased-sentiment")
tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")

app = Flask(__name__)

# ------------------------------------------------------------
# ПЕРЕВОДЫ: русский, белорусский, английский, немецкий
# ------------------------------------------------------------
translations = {
    "ru": {
        "title": "DOORS · КИНО",
        "subtitle": "отель между мирами — подбор фильма по вашей душе",
        "label_mood": "📜 ваше послание (настроение)",
        "placeholder_mood": "Тишина в коридоре... я чувствую усталость и хочу мистику...",
        "label_genre": "🔑 жанр (загляни в дверь)",
        "placeholder_genre": "ужасы, комедия, нуар…",
        "button": "🚪 ОТКРЫТЬ ДВЕРЬ 🚪",
        "empty_result": "❓ Тёмная комната молчит. Напиши, что чувствуешь, и выбери жанр… дверь откроется.",
        "footer": "👁️ СОВЕТ ИЗ-ЗА ДВЕРИ | анализ настроения + ruGPT‑3 | Roblox Doors эстетика",
        "recommendation_prefix": "🎬 Рекомендация (на русском):",
        "no_film": "не удалось подобрать фильм. Попробуйте другой жанр или переформулируйте описание.",
        "enter_text_error": "Пожалуйста, напишите, что вы чувствуете, чтобы определить настроение.",
        "mood_label": "Настроение:",
        "genre_label": "жанр:"
    },
    "be": {
        "title": "DOORS · КІНО",
        "subtitle": "гатэль паміж светамі — падбор фільма па вашай душы",
        "label_mood": "📜 ваша паведамленне (настрой)",
        "placeholder_mood": "Цішыня ў калідоры... я адчуваю стому і хачу містыку...",
        "label_genre": "🔑 жанр (загляні ў дзверы)",
        "placeholder_genre": "жахі, камедыя, нуар…",
        "button": "🚪 АДЧЫНІЦЬ ДЗВЕРЫ 🚪",
        "empty_result": "❓ Цёмны пакой маўчыць. Напішы, што адчуваеш, і выберы жанр… дзверы адчыняцца.",
        "footer": "👁️ ПАРАДА З-ЗА ДЗВЯРЭЙ | аналіз настрою + ruGPT‑3 | эстэтыка Roblox Doors",
        "recommendation_prefix": "🎬 Рэкамендацыя (на рускай):",
        "no_film": "не атрымалася падабраць фільм. Паспрабуйце іншы жанр ці перафармулюйце апісанне.",
        "enter_text_error": "Калі ласка, напішыце, што вы адчуваеце, каб вызначыць настрой.",
        "mood_label": "Настрой:",
        "genre_label": "жанр:"
    },
    "en": {
        "title": "DOORS · CINEMA",
        "subtitle": "hotel between worlds — film pick for your soul",
        "label_mood": "📜 your message (mood)",
        "placeholder_mood": "Silence in the hallway... I feel tired and want something mystical...",
        "label_genre": "🔑 genre (peek through the door)",
        "placeholder_genre": "horror, comedy, noir…",
        "button": "🚪 OPEN THE DOOR 🚪",
        "empty_result": "❓ The dark room is silent. Write how you feel and choose a genre… the door will open.",
        "footer": "👁️ ADVICE FROM BEHIND THE DOOR | mood analysis + ruGPT‑3 | Roblox Doors aesthetic",
        "recommendation_prefix": "🎬 Recommendation (in Russian):",
        "no_film": "could not pick a film. Try a different genre or rephrase your description.",
        "enter_text_error": "Please write what you feel to determine your mood.",
        "mood_label": "Mood:",
        "genre_label": "genre:"
    },
    "de": {
        "title": "DOORS · KINO",
        "subtitle": "Hotel zwischen den Welten — Filmauswahl für deine Seele",
        "label_mood": "📜 deine Nachricht (Stimmung)",
        "placeholder_mood": "Stille im Flur... ich fühle mich müde und will Mystisches...",
        "label_genre": "🔑 Genre (durch die Tür spähen)",
        "placeholder_genre": "Horror, Komödie, Noir…",
        "button": "🚪 TÜR ÖFFNEN 🚪",
        "empty_result": "❓ Der dunkle Raum schweigt. Schreibe, wie du dich fühlst, und wähle ein Genre… die Tür wird sich öffnen.",
        "footer": "👁️ RAT VON HINTER DER TÜR | Stimmungsanalyse + ruGPT‑3 | Roblox Doors Ästhetik",
        "recommendation_prefix": "🎬 Empfehlung (auf Russisch):",
        "no_film": "Konnte keinen Film auswählen. Versuche ein anderes Genre oder formuliere deine Beschreibung um.",
        "enter_text_error": "Bitte schreibe, wie du dich fühlst, um deine Stimmung zu bestimmen.",
        "mood_label": "Stimmung:",
        "genre_label": "Genre:"
    }
}

def get_translation(lang, key):
    return translations.get(lang, translations["ru"]).get(key, "")

def generate_recommendation(mood, genre=None):
    if genre and genre.strip():
        prompt = (f"Посоветуй только один популярный фильм в жанре {genre} для человека, у которого {mood} настроение. "
                  f"Напиши только название фильма, без описаний и комментариев.")
    else:
        prompt = (f"Посоветуй только один популярный фильм для человека, у которого {mood} настроение. "
                  f"Напиши только название фильма, без описаний и комментариев.")

    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_length=100,
        do_sample=True,
        top_p=0.7,
        temperature=0.5,
        num_return_sequences=1,
        no_repeat_ngram_size=3,
        early_stopping=True
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text[len(prompt):].strip()

def extract_film_title(generated_text: str) -> str:
    if not generated_text:
        return ""
    match = re.search(r"«([^»]{2,100})»", generated_text)
    if match:
        return match.group(1)
    match = re.search(r"\"([^\"]{2,100})\"", generated_text)
    if match:
        return match.group(1)
    lines = [line.strip() for line in generated_text.splitlines() if line.strip()]
    if lines:
        return lines[0][:100]
    return ""

@app.route("/", methods=["GET", "POST"])
def index():
    lang = request.args.get("lang", "ru")
    if request.method == "POST":
        lang = request.form.get("lang", "ru")
        user_text = request.form.get("message", "")
        genre_input = request.form.get("genre", "").strip()

        if not user_text:
            recommendation = get_translation(lang, "enter_text_error")
        else:
            result = sentiment_analyzer(user_text)[0]
            label = result["label"]
            mood = "хорошее" if label == "POSITIVE" else "плохое" if label == "NEGATIVE" else "нейтральное"

            raw_text = generate_recommendation(mood, genre_input if genre_input else None)
            film_title = extract_film_title(raw_text)

            if film_title:
                mood_display = f"{get_translation(lang, 'mood_label')} {mood}"
                genre_display = f", {get_translation(lang, 'genre_label')} {genre_input}" if genre_input else ""
                recommendation = f"{mood_display}{genre_display}<br>{get_translation(lang, 'recommendation_prefix')} <strong>{film_title}</strong>"
            else:
                recommendation = f"{get_translation(lang, 'mood_label')} {mood} – {get_translation(lang, 'no_film')}"
    else:
        user_text = ""
        genre_input = ""
        recommendation = ""

    t = translations.get(lang, translations["ru"])
    return render_template("index.html",
                           lang=lang,
                           t=t,
                           user_text=user_text,
                           genre_input=genre_input,
                           recommendation=recommendation)

if __name__ == "__main__":
    app.run(debug=True)