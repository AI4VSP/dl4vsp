import argostranslate.translate
import random
from tqdm import tqdm
import time


# 回译函数
def back_translate(number, text, tgt_languages, src_lang="en", num_sample=3):
    augmented_data = []



    for _ in tqdm(range(num_sample), desc=f"Generating samples {number} (total: {num_sample})"):
        # 随机选择一个目标语言
        tgt_lang = random.choice(tgt_languages)
        # 将文本从源语言翻译成目标语言
        translated_text = argostranslate.translate.translate(text, src_lang, tgt_lang)
        # 将翻译后的文本从目标语言翻译回源语言
        back_translated_text = argostranslate.translate.translate(translated_text, tgt_lang, src_lang)
        augmented_data.append(back_translated_text)

        time.sleep(1)

    return augmented_data