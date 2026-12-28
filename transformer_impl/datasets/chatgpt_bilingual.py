"""Bilingual (EN+ES) ChatGPT-Style 4-Stage Dataset Suite (`chatgpt_bilingual`).

Registers three datasets that ALL share the exact same single-digit-splitting
BPE tokenizer (`chatgpt_bilingual_v{vocab_size}_bpe.json`, `split_digits=True`)
so embeddings align 1-to-1 across Pre-training -> SFT -> DPO -> GRPO-R1 -> Serving:

1. `pretrain_chatgpt_bilingual` (100% dense, streamed & chunk-tokenized with low RAM):
   - 35% `HuggingFaceFW/fineweb-edu` (`sample-10BT`)
   - 20% `wikimedia/wikipedia` (`20231101.en`)
   - 20% `wikimedia/wikipedia` (`20231101.es`)
   - 15% `HuggingFaceTB/cosmopedia-100k`
   - 10% `Salesforce/wikitext` (`wikitext-103-raw-v1`)

2. `sft_chatgpt_bilingual` (NO dummy `<think>` on casual/factual chat; real `<<expr=val>>` TIR traces on math):
   - 20% `HuggingFaceH4/ultrachat_200k` (multi-turn EN chat)
   - 20% `bertin-project/alpaca-spanish` (ES instructions & chat)
   - 10% `OpenAssistant/oasst1` (multi-turn human EN+ES dialogues)
   - 15% `yahma/alpaca-cleaned` + `databricks/databricks-dolly-15k`
   -  5% Curated EN+ES World-Knowledge Fact QA (80+ capitals, planets, oceans, science, history)
   - 30% Reasoning curriculum: 15% `openai/gsm8k` + 15% progressive EN+ES Level 1-4 TIR curriculum

3. `dpo_chatgpt_bilingual`:
   - `argilla/ultrafeedback-binarized-preferences-cleaned` formatted as `User:/Assistant:` preference pairs
"""
import os
import re
import random
import torch

from . import register_dataset
from .base import BaseDatasetPreparer, DatasetOutput
from .tokenizer import train_bpe_tokenizer, BPETokenizer


_TOKENIZER_SEED_PHRASES = [
    "User: ¿Cuál es la capital de Colombia?\nAssistant:\nLa capital de Colombia es Bogotá.",
    "User: What is the capital of Japan?\nAssistant:\nThe capital of Japan is Tokyo.",
    "User: Si una tienda vende 12 manzanas a 3 dólares cada una, ¿cuánto dinero gana?\nAssistant:\n",
    "<think>\nStep 1: 12 * 3 = <<12*3=36>>36.\nPaso 1: 12 * 3 = <<12*3=36>>36.\n</think>\n\\boxed{36}",
    "System: You are a helpful bilingual (English and Spanish) AI assistant.\n",
    "á é í ó ú Á É Í Ó Ú ñ Ñ ü Ü ¿ ¡",
    "0 1 2 3 4 5 6 7 8 9 + - * / = << >> \\boxed{}",
]

# Comprehensive bilingual capitals (country_en, capital_en, country_es, capital_es, continent_en, continent_es)
_CAPITALS = [
    ("Colombia", "Bogotá", "Colombia", "Bogotá", "South America", "América del Sur"),
    ("Spain", "Madrid", "España", "Madrid", "Europe", "Europa"),
    ("Mexico", "Mexico City", "México", "Ciudad de México", "North America", "América del Norte"),
    ("Argentina", "Buenos Aires", "Argentina", "Buenos Aires", "South America", "América del Sur"),
    ("Chile", "Santiago", "Chile", "Santiago", "South America", "América del Sur"),
    ("Peru", "Lima", "Perú", "Lima", "South America", "América del Sur"),
    ("Venezuela", "Caracas", "Venezuela", "Caracas", "South America", "América del Sur"),
    ("Ecuador", "Quito", "Ecuador", "Quito", "South America", "América del Sur"),
    ("Bolivia", "Sucre and La Paz", "Bolivia", "Sucre (constitucional) y La Paz (sede de gobierno)", "South America", "América del Sur"),
    ("Uruguay", "Montevideo", "Uruguay", "Montevideo", "South America", "América del Sur"),
    ("Paraguay", "Asunción", "Paraguay", "Asunción", "South America", "América del Sur"),
    ("Brazil", "Brasília", "Brasil", "Brasilia", "South America", "América del Sur"),
    ("Cuba", "Havana", "Cuba", "La Habana", "North America", "América del Norte"),
    ("Dominican Republic", "Santo Domingo", "República Dominicana", "Santo Domingo", "North America", "América del Norte"),
    ("Costa Rica", "San José", "Costa Rica", "San José", "Central America", "América Central"),
    ("Panama", "Panama City", "Panamá", "Ciudad de Panamá", "Central America", "América Central"),
    ("Guatemala", "Guatemala City", "Guatemala", "Ciudad de Guatemala", "Central America", "América Central"),
    ("Honduras", "Tegucigalpa", "Honduras", "Tegucigalpa", "Central America", "América Central"),
    ("El Salvador", "San Salvador", "El Salvador", "San Salvador", "Central America", "América Central"),
    ("Nicaragua", "Managua", "Nicaragua", "Managua", "Central America", "América Central"),
    ("United States", "Washington, D.C.", "Estados Unidos", "Washington D. C.", "North America", "América del Norte"),
    ("Canada", "Ottawa", "Canadá", "Ottawa", "North America", "América del Norte"),
    ("United Kingdom", "London", "Reino Unido", "Londres", "Europe", "Europa"),
    ("France", "Paris", "Francia", "París", "Europe", "Europa"),
    ("Germany", "Berlin", "Alemania", "Berlín", "Europe", "Europa"),
    ("Italy", "Rome", "Italia", "Roma", "Europe", "Europa"),
    ("Portugal", "Lisbon", "Portugal", "Lisboa", "Europe", "Europa"),
    ("Netherlands", "Amsterdam", "Países Bajos", "Ámsterdam", "Europe", "Europa"),
    ("Belgium", "Brussels", "Bélgica", "Bruselas", "Europe", "Europa"),
    ("Switzerland", "Bern", "Suiza", "Berna", "Europe", "Europa"),
    ("Austria", "Vienna", "Austria", "Viena", "Europe", "Europa"),
    ("Poland", "Warsaw", "Polonia", "Varsovia", "Europe", "Europa"),
    ("Czech Republic", "Prague", "República Checa", "Praga", "Europe", "Europa"),
    ("Hungary", "Budapest", "Hungría", "Budapest", "Europe", "Europa"),
    ("Romania", "Bucharest", "Rumanía", "Bucarest", "Europe", "Europa"),
    ("Bulgaria", "Sofia", "Bulgaria", "Sofía", "Europe", "Europa"),
    ("Greece", "Athens", "Grecia", "Atenas", "Europe", "Europa"),
    ("Sweden", "Stockholm", "Suecia", "Estocolmo", "Europe", "Europa"),
    ("Norway", "Oslo", "Noruega", "Oslo", "Europe", "Europa"),
    ("Denmark", "Copenhagen", "Dinamarca", "Copenhague", "Europe", "Europa"),
    ("Finland", "Helsinki", "Finlandia", "Helsinki", "Europe", "Europa"),
    ("Ireland", "Dublin", "Irlanda", "Dublín", "Europe", "Europa"),
    ("Iceland", "Reykjavik", "Islandia", "Reikiavik", "Europe", "Europa"),
    ("Ukraine", "Kyiv", "Ucrania", "Kiev", "Europe", "Europa"),
    ("Russia", "Moscow", "Rusia", "Moscú", "Europe and Asia", "Europa y Asia"),
    ("Turkey", "Ankara", "Turquía", "Ankara", "Asia and Europe", "Asia y Europa"),
    ("Japan", "Tokyo", "Japón", "Tokio", "Asia", "Asia"),
    ("China", "Beijing", "China", "Pekín", "Asia", "Asia"),
    ("South Korea", "Seoul", "Corea del Sur", "Seúl", "Asia", "Asia"),
    ("India", "New Delhi", "India", "Nueva Delhi", "Asia", "Asia"),
    ("Pakistan", "Islamabad", "Pakistán", "Islamabad", "Asia", "Asia"),
    ("Bangladesh", "Dhaka", "Bangladés", "Daca", "Asia", "Asia"),
    ("Thailand", "Bangkok", "Tailandia", "Bangkok", "Asia", "Asia"),
    ("Vietnam", "Hanoi", "Vietnam", "Hanói", "Asia", "Asia"),
    ("Indonesia", "Jakarta", "Indonesia", "Yakarta", "Asia", "Asia"),
    ("Philippines", "Manila", "Filipinas", "Manila", "Asia", "Asia"),
    ("Malaysia", "Kuala Lumpur", "Malasia", "Kuala Lumpur", "Asia", "Asia"),
    ("Singapore", "Singapore", "Singapur", "Singapur", "Asia", "Asia"),
    ("Iran", "Tehran", "Irán", "Teherán", "Asia", "Asia"),
    ("Iraq", "Baghdad", "Irak", "Bagdad", "Asia", "Asia"),
    ("Saudi Arabia", "Riyadh", "Arabia Saudita", "Riad", "Asia", "Asia"),
    ("Israel", "Jerusalem", "Israel", "Jerusalén", "Asia", "Asia"),
    ("Egypt", "Cairo", "Egipto", "El Cairo", "Africa", "África"),
    ("Morocco", "Rabat", "Marruecos", "Rabat", "Africa", "África"),
    ("Algeria", "Algiers", "Argelia", "Argel", "Africa", "África"),
    ("Tunisia", "Tunis", "Túnez", "Túnez", "Africa", "África"),
    ("Nigeria", "Abuja", "Nigeria", "Abuya", "Africa", "África"),
    ("Kenya", "Nairobi", "Kenia", "Nairobi", "Africa", "África"),
    ("Ethiopia", "Addis Ababa", "Etiopía", "Adís Abeba", "Africa", "África"),
    ("South Africa", "Pretoria, Cape Town, and Bloemfontein", "Sudáfrica", "Pretoria, Ciudad del Cabo y Bloemfontein", "Africa", "África"),
    ("Ghana", "Accra", "Ghana", "Acra", "Africa", "África"),
    ("Senegal", "Dakar", "Senegal", "Dakar", "Africa", "África"),
    ("Australia", "Canberra", "Australia", "Canberra", "Oceania", "Oceanía"),
    ("New Zealand", "Wellington", "Nueva Zelanda", "Wellington", "Oceania", "Oceanía"),
    ("Croatia", "Zagreb", "Croacia", "Zagreb", "Europe", "Europa"),
    ("Serbia", "Belgrade", "Serbia", "Belgrado", "Europe", "Europa"),
    ("Slovakia", "Bratislava", "Eslovaquia", "Bratislava", "Europe", "Europa"),
    ("Slovenia", "Ljubljana", "Eslovenia", "Liubliana", "Europe", "Europa"),
    ("Estonia", "Tallinn", "Estonia", "Tallin", "Europe", "Europa"),
    ("Latvia", "Riga", "Letonia", "Riga", "Europe", "Europa"),
    ("Lithuania", "Vilnius", "Lituania", "Vilna", "Europe", "Europa"),
    ("Equatorial Guinea", "Malabo", "Guinea Ecuatorial", "Malabo", "Africa", "África"),
]

_SCIENCE_AND_WORLD_FACTS = [
    ("What planet is closest to the Sun?", "Mercury is the planet closest to the Sun.",
     "¿Cuál es el planeta más cercano al Sol?", "Mercurio es el planeta más cercano al Sol."),
    ("What is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system.",
     "¿Cuál es el planeta más grande del sistema solar?", "Júpiter es el planeta más grande del sistema solar."),
    ("Which planet is known as the Red Planet?", "Mars is known as the Red Planet because of iron oxide on its surface.",
     "¿Qué planeta es conocido como el planeta rojo?", "Marte es conocido como el planeta rojo debido al óxido de hierro en su superficie."),
    ("What is the chemical symbol for water?", "The chemical formula for water is H2O (two hydrogen atoms and one oxygen atom).",
     "¿Cuál es la fórmula química del agua?", "La fórmula química del agua es H2O (dos átomos de hidrógeno y uno de oxígeno)."),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au.",
     "¿Cuál es el símbolo químico del oro?", "El símbolo químico del oro es Au."),
    ("What is the chemical symbol for oxygen?", "The chemical symbol for oxygen is O.",
     "¿Cuál es el símbolo químico del oxígeno?", "El símbolo químico del oxígeno es O."),
    ("What is the chemical symbol for carbon?", "The chemical symbol for carbon is C.",
     "¿Cuál es el símbolo químico del carbono?", "El símbolo químico del carbono es C."),
    ("What is the largest ocean on Earth?", "The Pacific Ocean is the largest ocean on Earth.",
     "¿Cuál es el océano más grande de la Tierra?", "El océano Pacífico es el océano más grande de la Tierra."),
    ("What is the longest river in South America?", "The Amazon River is the longest river in South America.",
     "¿Cuál es el río más largo de América del Sur?", "El río Amazonas es el río más largo de América del Sur."),
    ("What is the highest mountain in the world?", "Mount Everest is the highest mountain above sea level at 8,849 meters.",
     "¿Cuál es la montaña más alta del mundo?", "El monte Everest es la montaña más alta sobre el nivel del mar, con 8.849 metros."),
    ("What gas do plants absorb during photosynthesis?", "Plants absorb carbon dioxide (CO2) and release oxygen (O2) during photosynthesis.",
     "¿Qué gas absorben las plantas durante la fotosíntesis?", "Las plantas absorben dióxido de carbono (CO2) y liberan oxígeno (O2) durante la fotosíntesis."),
    ("What is gravity?", "Gravity is the fundamental force that attracts objects with mass toward one another. On Earth, it keeps objects grounded and holds the Moon in orbit.",
     "¿Qué es la gravedad?", "La gravedad es la fuerza fundamental que atrae a los objetos con masa entre sí. En la Tierra nos mantiene sobre el suelo y mantiene a la Luna en órbita."),
    ("Who wrote Don Quixote?", "Miguel de Cervantes wrote Don Quixote.",
     "¿Quién escribió Don Quijote de la Mancha?", "Miguel de Cervantes escribió Don Quijote de la Mancha."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa.",
     "¿Quién pintó la Mona Lisa?", "Leonardo da Vinci pintó la Mona Lisa."),
    ("Who formulated the theory of relativity?", "Albert Einstein formulated the theory of special and general relativity.",
     "¿Quién formuló la teoría de la relatividad?", "Albert Einstein formuló las teorías de la relatividad especial y general."),
    ("How many continents are there on Earth?", "There are commonly recognized to be seven continents: Africa, Antarctica, Asia, Europe, North America, Oceania (Australia), and South America.",
     "¿Cuántos continentes hay en la Tierra?", "Generalmente se reconocen siete continentes (o seis según el modelo que une América): África, Antártida, Asia, Europa, América del Norte, Oceanía y América del Sur."),
    ("What is the speed of light in a vacuum?", "The speed of light in a vacuum is approximately 299,792 kilometers per second.",
     "¿Cuál es la velocidad de la luz en el vacío?", "La velocidad de la luz en el vacío es aproximadamente 299.792 kilómetros por segundo."),
    ("In what year did humans first land on the Moon?", "Humans first landed on the Moon in 1969 during the Apollo 11 mission.",
     "¿En qué año llegó el ser humano a la Luna por primera vez?", "El ser humano llegó a la Luna por primera vez en 1969 durante la misión Apolo 11."),
    ("How many days are in a year?", "A standard year has 365 days, and a leap year has 366 days.",
     "¿Cuántos días tiene un año?", "Un año normal tiene 365 días y un año bisiesto tiene 366 días."),
    ("What is the largest mammal on Earth?", "The blue whale is the largest mammal on Earth.",
     "¿Cuál es el mamífero más grande de la Tierra?", "La ballena azul es el mamífero más grande de la Tierra."),
    ("Hello! How are you?", "Hello! I am doing well, thank you. How can I help you today?",
     "¡Hola! ¿Cómo estás?", "¡Hola! Estoy muy bien, gracias. ¿En qué puedo ayudarte hoy?"),
    ("Who are you?", "I am a bilingual (English and Spanish) AI assistant trained to answer questions and solve problems step by step.",
     "¿Quién eres?", "Soy un asistente de inteligencia artificial bilingüe (español e inglés) entrenado para responder preguntas y resolver problemas paso a paso."),
]


def _shared_tokenizer_path(cache_dir: str, vocab_size: int) -> str:
    return os.path.join(cache_dir, f"chatgpt_bilingual_v{vocab_size}_bpe.json")


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _build_bilingual_fact_qa(rng: random.Random, target_count: int) -> list[tuple[str, str, str]]:
    """Generate diverse EN & ES factual QA triples (direct answers, NO dummy <think>)."""
    pool: list[tuple[str, str, str]] = []
    for c_en, cap_en, c_es, cap_es, cont_en, cont_es in _CAPITALS:
        # Spanish phrasings
        es_prompts = [
            (f"¿Cuál es la capital de {c_es}?", f"La capital de {c_es} es {cap_es}."),
            (f"Dime la capital de {c_es}.", f"La capital de {c_es} es {cap_es}."),
            (f"Cual es la capital de {c_es}", f"La capital de {c_es} es {cap_es}."),
            (f"¿En qué continente está {c_es} y cuál es su capital?", f"{c_es} está en {cont_es} y su capital es {cap_es}."),
        ]
        # English phrasings
        en_prompts = [
            (f"What is the capital of {c_en}?", f"The capital of {c_en} is {cap_en}."),
            (f"Tell me the capital city of {c_en}.", f"The capital of {c_en} is {cap_en}."),
            (f"What is the capital of {c_en} and what continent is it in?", f"The capital of {c_en} is {cap_en}, and it is located in {cont_en}."),
        ]
        for q, a in es_prompts + en_prompts:
            pool.append((f"User: {q}\nAssistant:\n", a, ""))

    for q_en, a_en, q_es, a_es in _SCIENCE_AND_WORLD_FACTS:
        pool.append((f"User: {q_en}\nAssistant:\n", a_en, ""))
        pool.append((f"User: {q_es}\nAssistant:\n", a_es, ""))

    rng.shuffle(pool)
    out: list[tuple[str, str, str]] = []
    while len(out) < target_count:
        chunk = list(pool)
        rng.shuffle(chunk)
        out.extend(chunk)
    return out[:target_count]


def _gen_curriculum_item(rng: random.Random, level: int) -> tuple[str, str, str]:
    """Generate EN/ES reasoning curriculum item with exact `<<expr=val>>` TIR calculator trace."""
    spanish = rng.random() < 0.45

    if level == 1:
        # Level 1: Single-step arithmetic (a + b, a - b, a * b, a / b)
        op = rng.choice(["+", "-", "*", "/"])
        if op == "+":
            a, b = rng.randint(1, 250), rng.randint(1, 250)
            r = a + b
        elif op == "-":
            a = rng.randint(10, 300)
            b = rng.randint(1, a)
            r = a - b
        elif op == "*":
            a, b = rng.randint(2, 30), rng.randint(2, 20)
            r = a * b
        else:
            b = rng.randint(2, 20)
            r = rng.randint(2, 25)
            a = b * r
        q = (f"¿Cuánto es {a} {op} {b}?" if spanish else f"What is {a} {op} {b}?")
        if rng.random() < 0.5 and not spanish:
            q = f"Compute {a} {op} {b}"
        step_lbl = "Paso" if spanish else "Step"
        ans = f"<think>\n{step_lbl} 1: {a} {op} {b} = <<{a}{op}{b}={r}>>{r}.\n</think>\n\\boxed{{{r}}}"
        return (f"User: {q}\nAssistant:\n", ans, str(r))

    if level == 2:
        # Level 2: Two-step expressions
        a, b, c = rng.randint(2, 40), rng.randint(2, 25), rng.randint(2, 12)
        op1 = rng.choice(["+", "-"])
        if op1 == "-" and b >= a:
            a, b = b + rng.randint(1, 15), b
        s1 = a + b if op1 == "+" else a - b
        op2 = rng.choice(["*", "+", "-"])
        if op2 == "*":
            r = s1 * c
        elif op2 == "+":
            r = s1 + c
        else:
            r = s1 - c
        expr = f"({a} {op1} {b}) {op2} {c}"
        q = (f"Calcula {expr}" if spanish else f"Compute {expr}")
        step_lbl = "Paso" if spanish else "Step"
        ans = (
            f"<think>\n"
            f"{step_lbl} 1: {a} {op1} {b} = <<{a}{op1}{b}={s1}>>{s1}.\n"
            f"{step_lbl} 2: {s1} {op2} {c} = <<{s1}{op2}{c}={r}>>{r}.\n"
            f"</think>\n\\boxed{{{r}}}"
        )
        return (f"User: {q}\nAssistant:\n", ans, str(r))

    if level == 3:
        # Level 3: Three-step arithmetic OR linear equation
        if rng.random() < 0.5:
            a, b, c, d = rng.randint(2, 25), rng.randint(2, 15), rng.randint(2, 9), rng.randint(1, 20)
            op1 = rng.choice(["+", "-"])
            if op1 == "-" and b >= a:
                a, b = b + rng.randint(2, 12), b
            s1 = a + b if op1 == "+" else a - b
            s2 = s1 * c
            op3 = rng.choice(["+", "-"])
            r = s2 + d if op3 == "+" else s2 - d
            expr = f"({a} {op1} {b}) * {c} {op3} {d}"
            q = (f"Calcula {expr}" if spanish else f"Compute {expr}")
            step_lbl = "Paso" if spanish else "Step"
            ans = (
                f"<think>\n"
                f"{step_lbl} 1: {a} {op1} {b} = <<{a}{op1}{b}={s1}>>{s1}.\n"
                f"{step_lbl} 2: {s1} * {c} = <<{s1}*{c}={s2}>>{s2}.\n"
                f"{step_lbl} 3: {s2} {op3} {d} = <<{s2}{op3}{d}={r}>>{r}.\n"
                f"</think>\n\\boxed{{{r}}}"
            )
            return (f"User: {q}\nAssistant:\n", ans, str(r))
        # Linear equation ax + b = c
        a = rng.randint(2, 12)
        x = rng.randint(1, 25)
        b = rng.randint(1, 30)
        c = a * x + b
        s1 = c - b
        if spanish:
            q = f"Resuelve para x: {a}x + {b} = {c}"
            ans = (
                f"<think>\n"
                f"Paso 1: Resta {b} en ambos lados: {a}x = {c} - {b} = <<{c}-{b}={s1}>>{s1}.\n"
                f"Paso 2: Divide entre {a}: x = {s1} / {a} = <<{s1}/{a}={x}>>{x}.\n"
                f"</think>\n\\boxed{{{x}}}"
            )
        else:
            q = f"Solve for x: {a}x + {b} = {c}"
            ans = (
                f"<think>\n"
                f"Step 1: Subtract {b} from both sides: {a}x = {c} - {b} = <<{c}-{b}={s1}>>{s1}.\n"
                f"Step 2: Divide by {a}: x = {s1} / {a} = <<{s1}/{a}={x}>>{x}.\n"
                f"</think>\n\\boxed{{{x}}}"
            )
        return (f"User: {q}\nAssistant:\n", ans, str(x))

    # Level 4: Bilingual word problems with TIR calculator traces
    qty = rng.randint(3, 25)
    price = rng.randint(2, 18)
    total = qty * price
    item_pairs = [
        ("apples", "manzanas"),
        ("books", "libros"),
        ("notebooks", "cuadernos"),
        ("tickets", "entradas"),
        ("pencils", "lápices"),
    ]
    item_en, item_es = rng.choice(item_pairs)
    if rng.random() < 0.55:
        if spanish:
            q = f"Si una tienda vende {qty} {item_es} a {price} dólares cada una, ¿cuánto dinero gana?"
            ans = (
                f"<think>\n"
                f"Paso 1: Multiplica la cantidad por el precio: {qty} * {price} = <<{qty}*{price}={total}>>{total}.\n"
                f"</think>\n\\boxed{{{total}}}"
            )
        else:
            q = f"If a store sells {qty} {item_en} at {price} dollars each, how much money does it make?"
            ans = (
                f"<think>\n"
                f"Step 1: Multiply quantity by price: {qty} * {price} = <<{qty}*{price}={total}>>{total}.\n"
                f"</think>\n\\boxed{{{total}}}"
            )
        return (f"User: {q}\nAssistant:\n", ans, str(total))

    # Two-step word problem with bonus/discount
    discount = rng.randint(1, min(15, total - 1))
    final = total - discount
    if spanish:
        q = f"Ana compra {qty} {item_es} a {price} dólares cada una y recibe un descuento de {discount} dólares. ¿Cuánto paga en total?"
        ans = (
            f"<think>\n"
            f"Paso 1: Calcula el costo inicial: {qty} * {price} = <<{qty}*{price}={total}>>{total}.\n"
            f"Paso 2: Resta el descuento: {total} - {discount} = <<{total}-{discount}={final}>>{final}.\n"
            f"</think>\n\\boxed{{{final}}}"
        )
    else:
        q = f"Ana buys {qty} {item_en} at {price} dollars each and gets a {discount} dollar discount. How much does she pay in total?"
        ans = (
            f"<think>\n"
            f"Step 1: Compute the subtotal: {qty} * {price} = <<{qty}*{price}={total}>>{total}.\n"
            f"Step 2: Subtract the discount: {total} - {discount} = <<{total}-{discount}={final}>>{final}.\n"
            f"</think>\n\\boxed{{{final}}}"
        )
    return (f"User: {q}\nAssistant:\n", ans, str(final))


def _iter_domain_texts(name: str, target_chars: int):
    """Yield cleaned documents from a single HF streaming source up to `target_chars`."""
    from datasets import load_dataset
    total = 0
    if name == "fineweb_edu":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        for row in ds:
            t = _clean_text(row.get("text") or "")
            if len(t) < 160:
                continue
            t = t[:8000]
            yield t
            total += len(t)
            if total >= target_chars:
                return
    elif name in ("wiki_en", "wiki_es"):
        cfg_name = "20231101.en" if name == "wiki_en" else "20231101.es"
        ds = load_dataset("wikimedia/wikipedia", cfg_name, split="train", streaming=True)
        for row in ds:
            title = (row.get("title") or "").strip()
            body = _clean_text(row.get("text") or "")
            if len(body) < 140:
                continue
            doc = f"{title}\n\n{body[:8000]}" if title else body[:8000]
            yield doc
            total += len(doc)
            if total >= target_chars:
                return
    elif name == "cosmopedia":
        ds = load_dataset("HuggingFaceTB/cosmopedia-100k", split="train", streaming=True)
        for row in ds:
            t = _clean_text(row.get("text") or "")
            if len(t) < 140:
                continue
            t = t[:6000]
            yield t
            total += len(t)
            if total >= target_chars:
                return
    elif name == "wikitext103":
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        buf: list[str] = []
        for row in ds:
            line = (row.get("text") or "").strip()
            if not line or (line.startswith("= ") and line.endswith(" =")):
                if buf:
                    para = _clean_text("\n".join(buf))
                    buf = []
                    if len(para) >= 120:
                        para = para[:6000]
                        yield para
                        total += len(para)
                        if total >= target_chars:
                            return
                continue
            buf.append(line)


def _offline_bilingual_docs(target_chars: int, rng: random.Random) -> list[str]:
    seeds = [
        "Bogotá es la capital de Colombia y está ubicada en la región andina de América del Sur. "
        "La capital de España es Madrid, en Europa, y la capital de Japón es Tokio, en Asia.",
        "Bogota is the capital of Colombia in South America. Paris is the capital of France, "
        "and Tokyo is the capital of Japan. Mercury is the closest planet to the Sun.",
        "Gravity pulls objects with mass toward one another. Plants perform photosynthesis using sunlight, "
        "water, and carbon dioxide to produce glucose and oxygen.",
        "La gravedad atrae objetos con masa entre sí. Las plantas realizan la fotosíntesis usando luz solar, "
        "agua y dióxido de carbono para producir glucosa y oxígeno.",
    ]
    out, total, i = [], 0, 0
    while total < target_chars:
        doc = seeds[i % len(seeds)]
        out.append(doc)
        total += len(doc)
        i += 1
    rng.shuffle(out)
    return out


@register_dataset("pretrain_chatgpt_bilingual")
class PretrainChatGPTBilingualPreparer(BaseDatasetPreparer):
    def prepare(self, cfg):
        seed = int(cfg.get("seed", 42))
        rng = random.Random(seed)
        max_train = int(cfg.get("max_train_chunks", 400000))
        max_test = int(cfg.get("max_test_chunks", 500))
        max_seq_len = int(cfg.get("max_seq_len", 384))
        vocab_size = int(cfg.get("vocab_size", 32000))
        cache_dir = cfg.get("cache_dir", "./data")
        offline_only = bool(cfg.get("offline_only", False))

        os.makedirs(cache_dir, exist_ok=True)
        tok_path = _shared_tokenizer_path(cache_dir, vocab_size)
        chunk_cache = os.path.join(
            cache_dir,
            f"pretrain_chatgpt_bilingual_v{vocab_size}_s{max_seq_len}_n{max_train}_t{max_test}.pt",
        )

        if not offline_only and os.path.exists(chunk_cache) and os.path.exists(tok_path):
            tokenizer = BPETokenizer(path=tok_path, split_digits=True)
            saved = torch.load(chunk_cache, weights_only=True)
            train_t = saved["train"]
            test_t = saved["test"]
            print(
                f"  [pretrain_chatgpt_bilingual] loaded cache: train={len(train_t):,} "
                f"test={len(test_t):,} seq={max_seq_len} vocab={tokenizer.vocab_size}"
            )
            return DatasetOutput(
                train_data=train_t.tolist(),
                test_data=test_t.tolist(),
                vocab_size=tokenizer.vocab_size,
                pad_token_id=tokenizer.pad_token_id,
                tokenizer=tokenizer,
            )

        target_tokens = (max_train + max_test) * max_seq_len
        target_chars = int(target_tokens * 4.5)

        if offline_only:
            offline_docs = _offline_bilingual_docs(target_chars, rng)
            if not os.path.exists(tok_path):
                tokenizer = train_bpe_tokenizer(
                    offline_docs + (_TOKENIZER_SEED_PHRASES * 20),
                    vocab_size=vocab_size,
                    cache_path=tok_path,
                    split_digits=True,
                )
            else:
                tokenizer = BPETokenizer(path=tok_path, split_digits=True)
            eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
            stream = []
            for d in offline_docs:
                stream.extend(tokenizer.encode(d))
                stream.append(eos_id)
                if len(stream) >= target_tokens:
                    break
            n_chunks = len(stream) // max_seq_len
            chunks = [stream[i * max_seq_len:(i + 1) * max_seq_len] for i in range(n_chunks)]
            test_chunks = chunks[-max_test:] if len(chunks) > max_test else chunks[-max(1, len(chunks)//5):]
            train_chunks = chunks[:-len(test_chunks)][:max_train]
            return DatasetOutput(
                train_data=[{"input_ids": c} for c in train_chunks],
                test_data=[{"input_ids": c} for c in test_chunks],
                vocab_size=tokenizer.vocab_size,
                pad_token_id=tokenizer.pad_token_id,
                tokenizer=tokenizer,
            )

        # 1. Train shared 32K single-digit bilingual BPE tokenizer on a fast balanced sample
        if not os.path.exists(tok_path):
            print(f"  [pretrain_chatgpt_bilingual] sampling EN+ES corpus for 32K digit-splitting BPE...")
            sample_docs: list[str] = []
            for dom, chars in [
                ("fineweb_edu", 4_000_000),
                ("wiki_en", 4_000_000),
                ("wiki_es", 4_000_000),
                ("cosmopedia", 3_000_000),
                ("wikitext103", 1_500_000),
            ]:
                try:
                    sample_docs.extend(list(_iter_domain_texts(dom, chars)))
                    print(f"    tokenizer sample {dom}: total={len(sample_docs):,} docs")
                except Exception as e:
                    print(f"    tokenizer sample warning {dom}: {e}")
            sample_docs.extend(_TOKENIZER_SEED_PHRASES * 30)
            rng.shuffle(sample_docs)
            tokenizer = train_bpe_tokenizer(
                sample_docs,
                vocab_size=vocab_size,
                cache_path=tok_path,
                split_digits=True,
            )
            del sample_docs
            print(f"  [pretrain_chatgpt_bilingual] saved shared tokenizer -> {tok_path} (v={tokenizer.vocab_size})")
        else:
            tokenizer = BPETokenizer(path=tok_path, split_digits=True)

        # 2. Stream & tokenize each domain in small batches straight into compact int32 chunks (low RAM)
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
        domain_weights = [
            ("fineweb_edu", 0.35),
            ("wiki_en", 0.20),
            ("wiki_es", 0.20),
            ("cosmopedia", 0.15),
            ("wikitext103", 0.10),
        ]
        all_chunks: list[list[int]] = []
        tok_buf: list[int] = []
        needed_chunks = max_train + max_test

        for dom, weight in domain_weights:
            dom_chars = int(target_chars * weight)
            dom_max_chunks = int(needed_chunks * weight) + 50
            dom_chunks_before = len(all_chunks)
            batch: list[str] = []
            print(f"  [pretrain_chatgpt_bilingual] streaming {dom} (~{dom_chars/1e6:.1f}M chars)...")
            try:
                for doc in _iter_domain_texts(dom, dom_chars):
                    batch.append(doc)
                    if len(batch) >= 256:
                        encs = tokenizer.tokenizer.encode_batch(batch)
                        batch.clear()
                        for enc in encs:
                            if enc.ids:
                                tok_buf.extend(enc.ids)
                                tok_buf.append(eos_id)
                        while len(tok_buf) >= max_seq_len:
                            all_chunks.append(tok_buf[:max_seq_len])
                            del tok_buf[:max_seq_len]
                        if (len(all_chunks) - dom_chunks_before) >= dom_max_chunks:
                            break
                if batch:
                    encs = tokenizer.tokenizer.encode_batch(batch)
                    for enc in encs:
                        if enc.ids:
                            tok_buf.extend(enc.ids)
                            tok_buf.append(eos_id)
                    while len(tok_buf) >= max_seq_len:
                        all_chunks.append(tok_buf[:max_seq_len])
                        del tok_buf[:max_seq_len]
                print(f"    {dom}: +{len(all_chunks) - dom_chunks_before:,} chunks (total={len(all_chunks):,})")
            except Exception as e:
                print(f"    [pretrain_chatgpt_bilingual] Warning: {dom} failed ({e}); continuing.")

        if not all_chunks:
            raise RuntimeError("pretrain_chatgpt_bilingual streamed 0 chunks.")

        rng.shuffle(all_chunks)
        test_chunks = all_chunks[-max_test:]
        train_chunks = all_chunks[:-max_test][:max_train]
        train_t = torch.tensor(train_chunks, dtype=torch.int32)
        test_t = torch.tensor(test_chunks, dtype=torch.int32)
        torch.save({"train": train_t, "test": test_t}, chunk_cache)
        print(
            f"  [pretrain_chatgpt_bilingual] cached train={len(train_t):,} "
            f"({len(train_t)*max_seq_len/1e6:.2f}M tok, 100% dense) test={len(test_t):,} vocab={tokenizer.vocab_size}"
        )
        return DatasetOutput(
            train_data=train_t.tolist(),
            test_data=test_t.tolist(),
            vocab_size=tokenizer.vocab_size,
            pad_token_id=tokenizer.pad_token_id,
            tokenizer=tokenizer,
        )


def _format_ultrachat_item(row: dict, rng: random.Random) -> tuple[str, str, str] | None:
    msgs = row.get("messages") or []
    cleaned = []
    for m in msgs:
        role = (m.get("role") or "").strip().lower()
        content = (m.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            cleaned.append((role, content))
    if len(cleaned) < 2 or cleaned[0][0] != "user":
        return None
    max_pairs = 2 if (len(cleaned) >= 4 and rng.random() < 0.4) else 1
    sel = cleaned[: max_pairs * 2]
    if sel[-1][0] != "assistant":
        sel.pop()
    if len(sel) < 2 or sel[-1][0] != "assistant":
        return None
    parts = [f"User: {c}" if r == "user" else f"Assistant:\n{c}" for r, c in sel[:-1]]
    prompt = "\n".join(parts) + "\nAssistant:\n"
    resp = sel[-1][1]
    if len(prompt) + len(resp) > 1250:
        return None
    return (prompt, resp, "")


def _load_oasst1_bilingual(target: int, rng: random.Random) -> list[tuple[str, str, str]]:
    from datasets import load_dataset
    ds = load_dataset("OpenAssistant/oasst1", split="train")
    by_id: dict[str, dict] = {}
    for row in ds:
        lang = row.get("lang")
        if lang in ("en", "es"):
            by_id[row["message_id"]] = row
    pairs: list[tuple[str, str, str]] = []
    for row in by_id.values():
        if row.get("role") != "assistant":
            continue
        pid = row.get("parent_id")
        if not pid or pid not in by_id:
            continue
        parent = by_id[pid]
        if parent.get("role") != "prompter":
            continue
        q = (parent.get("text") or "").strip()
        a = (row.get("text") or "").strip()
        if not q or not a or len(q) + len(a) > 1100:
            continue
        pairs.append((f"User: {q}\nAssistant:\n", a, ""))
    rng.shuffle(pairs)
    return pairs[:target]


@register_dataset("sft_chatgpt_bilingual")
class SFTChatGPTBilingualPreparer(BaseDatasetPreparer):
    def prepare(self, cfg):
        seed = int(cfg.get("seed", 42))
        rng = random.Random(seed)
        max_train = int(cfg.get("max_train_chunks", 40000))
        max_test = int(cfg.get("max_test_chunks", 400))
        max_seq_len = int(cfg.get("max_seq_len", 384))
        vocab_size = int(cfg.get("vocab_size", 32000))
        cache_dir = cfg.get("cache_dir", "./data")
        offline_only = bool(cfg.get("offline_only", False))

        os.makedirs(cache_dir, exist_ok=True)
        n_total = max_train + max_test
        raw_cache = os.path.join(cache_dir, f"sft_chatgpt_bilingual_raw_n{n_total}_s{seed}.pt")

        chat_triples: list[tuple[str, str, str]] = []
        math_triples: list[tuple[str, str, str]] = []

        if not offline_only and os.path.exists(raw_cache):
            cached = torch.load(raw_cache, weights_only=False)
            chat_triples = cached["chat_triples"]
            math_triples = cached["math_triples"]
            print(f"  [sft_chatgpt_bilingual] loaded raw cache: chat={len(chat_triples):,} math={len(math_triples):,}")
        else:
            n_uc = int(n_total * 0.20)
            n_alpaca_es = int(n_total * 0.20)
            n_oasst = int(n_total * 0.10)
            n_alpaca_en = int(n_total * 0.09)
            n_dolly = int(n_total * 0.06)
            n_facts = int(n_total * 0.05)
            n_gsm8k = int(n_total * 0.15)
            n_curr = max(4, n_total - (n_uc + n_alpaca_es + n_oasst + n_alpaca_en + n_dolly + n_facts + n_gsm8k))

            # Curated EN+ES World-Knowledge Fact QA (direct answers, zero dummy <think>)
            chat_triples.extend(_build_bilingual_fact_qa(rng, n_facts))

            if not offline_only:
                from datasets import load_dataset
                # 1. UltraChat 200k (EN multi-turn)
                try:
                    c = 0
                    for row in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True):
                        tr = _format_ultrachat_item(row, rng)
                        if tr:
                            chat_triples.append(tr)
                            c += 1
                            if c >= n_uc:
                                break
                    print(f"    ultrachat_200k: {c:,}")
                except Exception as e:
                    print(f"  [sft_chatgpt_bilingual] Warning ultrachat_200k: {e}")

                # 2. Alpaca Spanish (ES chat/instructions)
                try:
                    ds_es = load_dataset("bertin-project/alpaca-spanish", split="train")
                    idxs = list(range(len(ds_es)))
                    rng.shuffle(idxs)
                    c = 0
                    for i in idxs:
                        if c >= n_alpaca_es:
                            break
                        it = ds_es[i]
                        instr = (it.get("instruction") or "").strip()
                        inp = (it.get("input") or "").strip()
                        out = (it.get("output") or "").strip()
                        if not instr or not out or len(instr) + len(inp) + len(out) > 1100:
                            continue
                        u = f"{instr}\n{inp}" if inp else instr
                        chat_triples.append((f"User: {u}\nAssistant:\n", out, ""))
                        c += 1
                    print(f"    alpaca-spanish: {c:,}")
                except Exception as e:
                    print(f"  [sft_chatgpt_bilingual] Warning alpaca-spanish: {e}")

                # 3. OpenAssistant OASST1 (human multi-turn EN+ES)
                try:
                    oasst_pairs = _load_oasst1_bilingual(n_oasst, rng)
                    chat_triples.extend(oasst_pairs)
                    print(f"    oasst1 (EN+ES): {len(oasst_pairs):,}")
                except Exception as e:
                    print(f"  [sft_chatgpt_bilingual] Warning oasst1: {e}")

                # 4. Alpaca Cleaned (EN)
                try:
                    ds_en = load_dataset("yahma/alpaca-cleaned", split="train")
                    idxs = list(range(len(ds_en)))
                    rng.shuffle(idxs)
                    c = 0
                    for i in idxs:
                        if c >= n_alpaca_en:
                            break
                        it = ds_en[i]
                        instr = (it.get("instruction") or "").strip()
                        inp = (it.get("input") or "").strip()
                        out = (it.get("output") or "").strip()
                        if not instr or not out or len(instr) + len(inp) + len(out) > 1100:
                            continue
                        u = f"{instr}\n{inp}" if inp else instr
                        chat_triples.append((f"User: {u}\nAssistant:\n", out, ""))
                        c += 1
                    print(f"    alpaca-cleaned: {c:,}")
                except Exception as e:
                    print(f"  [sft_chatgpt_bilingual] Warning alpaca-cleaned: {e}")

                # 5. Databricks Dolly 15k (EN)
                try:
                    ds_dl = load_dataset("databricks/databricks-dolly-15k", split="train")
                    idxs = list(range(len(ds_dl)))
                    rng.shuffle(idxs)
                    c = 0
                    for i in idxs:
                        if c >= n_dolly:
                            break
                        it = ds_dl[i]
                        instr = (it.get("instruction") or "").strip()
                        ctx = (it.get("context") or "").strip()
                        out = (it.get("response") or "").strip()
                        if not instr or not out or len(instr) + len(ctx) + len(out) > 1100:
                            continue
                        u = f"{instr}\nContext: {ctx}" if ctx else instr
                        chat_triples.append((f"User: {u}\nAssistant:\n", out, ""))
                        c += 1
                    print(f"    dolly-15k: {c:,}")
                except Exception as e:
                    print(f"  [sft_chatgpt_bilingual] Warning dolly-15k: {e}")

                # 6. GSM8K (real CoT math with <<expr=val>> calculator traces)
                try:
                    gsm = load_dataset("openai/gsm8k", "main", split="train")
                    idxs = list(range(len(gsm)))
                    rng.shuffle(idxs)
                    c = 0
                    for i in idxs:
                        if c >= n_gsm8k:
                            break
                        it = gsm[i]
                        q = (it.get("question") or "").strip()
                        a = (it.get("answer") or "").strip()
                        if not q or not a or len(q) + len(a) > 1100:
                            continue
                        m = re.search(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", a)
                        if not m:
                            continue
                        ans_num = m.group(1).replace(",", "")
                        cot = a.split("####")[0].strip()
                        math_triples.append((
                            f"User: {q}\nAssistant:\n",
                            f"<think>\n{cot}\n</think>\n\\boxed{{{ans_num}}}",
                            ans_num,
                        ))
                        c += 1
                    print(f"    gsm8k: {c:,}")
                except Exception as e:
                    print(f"  [sft_chatgpt_bilingual] Warning gsm8k: {e}")

            # 7. Progressive EN+ES Reasoning Curriculum (Levels 1 -> 2 -> 3 -> 4 with TIR <<expr=val>>)
            target_math = max(len(math_triples) + n_curr, n_total - len(chat_triples))
            seen = {q for q, _, _ in math_triples}
            attempts = 0
            while len(math_triples) < target_math and attempts < target_math * 8:
                attempts += 1
                # Balanced curriculum across Levels 1, 2, 3, 4
                lvl = (attempts % 4) + 1
                triple = _gen_curriculum_item(rng, lvl)
                if triple[0] in seen:
                    continue
                seen.add(triple[0])
                math_triples.append(triple)

            rng.shuffle(chat_triples)
            rng.shuffle(math_triples)
            if not offline_only:
                torch.save({"chat_triples": chat_triples, "math_triples": math_triples}, raw_cache)

        n_test_chat = min(len(chat_triples) // 10, max_test // 2) if chat_triples else 0
        n_test_math = min(len(math_triples) // 10, max_test - n_test_chat)
        raw_test = chat_triples[:n_test_chat] + math_triples[:n_test_math]
        raw_train = chat_triples[n_test_chat:] + math_triples[n_test_math:]
        rng.shuffle(raw_train)
        rng.shuffle(raw_test)

        tok_path = _shared_tokenizer_path(cache_dir, vocab_size)
        if os.path.exists(tok_path):
            tokenizer = BPETokenizer(path=tok_path, split_digits=True)
        else:
            texts = [p + r for p, r, _ in raw_train[: min(10000, len(raw_train))]] + (_TOKENIZER_SEED_PHRASES * 10)
            tokenizer = train_bpe_tokenizer(texts, vocab_size=vocab_size, cache_path=tok_path, split_digits=True)

        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id

        def _encode_unpacked(items):
            out = []
            for prompt, resp, ans_num in items:
                p_ids = tokenizer.encode(prompt)
                r_ids = tokenizer.encode(resp)
                if eos_id is not None:
                    r_ids = r_ids + [eos_id]
                tokens = p_ids + r_ids
                if len(tokens) > max_seq_len or not p_ids or not r_ids:
                    continue
                pad_n = max_seq_len - len(tokens)
                padded = tokens + [pad_id] * pad_n
                labels = [-100] * len(p_ids) + r_ids + [-100] * pad_n
                out.append({
                    "input_ids": padded,
                    "labels": labels,
                    "attention_mask": [1] * len(tokens) + [0] * pad_n,
                    "prompt_ids": p_ids,
                    "text": padded,
                    "question": prompt,
                    "answer": resp,
                    "answer_num": ans_num,
                })
            return out

        def _encode_packed(items):
            packed_out = []
            buf_ids: list[int] = []
            buf_lbl: list[int] = []
            for prompt, resp, _ans in items:
                p_ids = tokenizer.encode(prompt)
                r_ids = tokenizer.encode(resp)
                if eos_id is not None:
                    r_ids = r_ids + [eos_id]
                tokens = p_ids + r_ids
                labels = [-100] * len(p_ids) + r_ids
                if not p_ids or not r_ids or len(tokens) > max_seq_len:
                    continue
                if len(buf_ids) + len(tokens) > max_seq_len:
                    if buf_ids:
                        pad_n = max_seq_len - len(buf_ids)
                        packed_out.append({
                            "input_ids": buf_ids + [pad_id] * pad_n,
                            "labels": buf_lbl + [-100] * pad_n,
                            "attention_mask": [1] * len(buf_ids) + [0] * pad_n,
                        })
                    buf_ids = list(tokens)
                    buf_lbl = list(labels)
                else:
                    buf_ids.extend(tokens)
                    buf_lbl.extend(labels)
            if buf_ids:
                pad_n = max_seq_len - len(buf_ids)
                packed_out.append({
                    "input_ids": buf_ids + [pad_id] * pad_n,
                    "labels": buf_lbl + [-100] * pad_n,
                    "attention_mask": [1] * len(buf_ids) + [0] * pad_n,
                })
            return packed_out

        use_packing = bool(cfg.get("packing", False))
        train_data = _encode_packed(raw_train) if use_packing else _encode_unpacked(raw_train)[:max_train]
        test_data = _encode_unpacked(raw_test)[:max_test]
        real_toks = sum(sum(x["attention_mask"]) for x in train_data)
        total_toks = max(1, len(train_data) * max_seq_len)
        print(
            f"  [sft_chatgpt_bilingual] prepared train={len(train_data):,} "
            f"({'packed' if use_packing else 'unpacked'}, density={100.0*real_toks/total_toks:.1f}%) "
            f"test={len(test_data)} (chat={len(chat_triples):,}, math={len(math_triples):,}, vocab={tokenizer.vocab_size})"
        )
        return DatasetOutput(
            train_data=train_data,
            test_data=test_data,
            vocab_size=tokenizer.vocab_size,
            pad_token_id=pad_id,
            tokenizer=tokenizer,
        )


def _extract_last_assistant(conv) -> str:
    if isinstance(conv, str):
        return conv.strip()
    if isinstance(conv, list):
        for m in reversed(conv):
            if isinstance(m, dict) and (m.get("role") or "").lower() == "assistant":
                return (m.get("content") or "").strip()
        if conv and isinstance(conv[-1], dict):
            return (conv[-1].get("content") or "").strip()
    return ""


@register_dataset("dpo_chatgpt_bilingual")
class DPOChatGPTBilingualPreparer(BaseDatasetPreparer):
    def prepare(self, cfg):
        seed = int(cfg.get("seed", 42))
        rng = random.Random(seed)
        max_train = int(cfg.get("max_train_chunks", 2000))
        max_test = int(cfg.get("max_test_chunks", 100))
        max_seq_len = int(cfg.get("max_seq_len", 384))
        vocab_size = int(cfg.get("vocab_size", 32000))
        cache_dir = cfg.get("cache_dir", "./data")
        offline_only = bool(cfg.get("offline_only", False))

        os.makedirs(cache_dir, exist_ok=True)
        tok_path = _shared_tokenizer_path(cache_dir, vocab_size)
        if os.path.exists(tok_path):
            tokenizer = BPETokenizer(path=tok_path, split_digits=True)
        else:
            tokenizer = train_bpe_tokenizer(
                _TOKENIZER_SEED_PHRASES * 20, vocab_size=vocab_size, cache_path=tok_path, split_digits=True
            )
        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id

        raw_pairs: list[tuple[str, str, str]] = []
        if offline_only:
            raw_pairs = [
                ("User: What is the capital of Colombia?\nAssistant:\n",
                 "The capital of Colombia is Bogotá.",
                 "I do not know what Colombia is."),
                ("User: ¿Cuál es la capital de España?\nAssistant:\n",
                 "La capital de España es Madrid.",
                 "La capital de España es una ciudad cualquiera."),
                ("User: What is 7 * 8?\nAssistant:\n",
                 "<think>\nStep 1: 7 * 8 = <<7*8=56>>56.\n</think>\n\\boxed{56}",
                 "<think>\nStep 1: 7 * 8 = 48.\n</think>\n\\boxed{48}"),
            ] * max(4, (max_train + max_test) // 3 + 1)
        else:
            from datasets import load_dataset
            ds = load_dataset("argilla/ultrafeedback-binarized-preferences-cleaned", split="train", streaming=True)
            for row in ds:
                q = (row.get("prompt") or "").strip()
                c = _extract_last_assistant(row.get("chosen"))
                r = _extract_last_assistant(row.get("rejected"))
                if not q or not c or not r or c == r:
                    continue
                if len(q) + max(len(c), len(r)) > 1100:
                    continue
                raw_pairs.append((f"User: {q}\nAssistant:\n", c, r))
                if len(raw_pairs) >= (max_train + max_test):
                    break

        rng.shuffle(raw_pairs)

        def _pad(ids: list[int]) -> list[int]:
            ids = ids[:max_seq_len]
            return ids + [pad_id] * (max_seq_len - len(ids))

        encoded = []
        for prompt, chosen, rejected in raw_pairs:
            p_ids = tokenizer.encode(prompt)
            c_ids = tokenizer.encode(chosen) + ([eos_id] if eos_id is not None else [])
            r_ids = tokenizer.encode(rejected) + ([eos_id] if eos_id is not None else [])
            if not p_ids or not c_ids or not r_ids:
                continue
            if len(p_ids) + len(c_ids) > max_seq_len or len(p_ids) + len(r_ids) > max_seq_len:
                continue
            encoded.append({
                "prompt": _pad(p_ids),
                "chosen": _pad(p_ids + c_ids),
                "rejected": _pad(p_ids + r_ids),
            })

        test_data = encoded[:max_test]
        train_data = encoded[max_test: max_test + max_train]
        if not train_data and test_data:
            train_data = list(test_data)
        print(
            f"  [dpo_chatgpt_bilingual] prepared train={len(train_data):,} "
            f"test={len(test_data):,} vocab={tokenizer.vocab_size}"
        )
        return DatasetOutput(
            train_data=train_data,
            test_data=test_data,
            vocab_size=tokenizer.vocab_size,
            pad_token_id=pad_id,
            tokenizer=tokenizer,
        )
