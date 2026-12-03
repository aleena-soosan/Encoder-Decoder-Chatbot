from tensorflow.keras.preprocessing.text import Tokenizer

questions = []
answers = []

with open("data/conversations.txt",
          encoding="utf-8") as f:

    for line in f:

        if "\t" in line:

            q, a = line.strip().split("\t")

            questions.append(q)
            answers.append(a)

print("Questions:")
print(questions)

print("\nAnswers:")
print(answers)

tokenizer = Tokenizer()

tokenizer.fit_on_texts(
    questions + answers
)

print("\nVocabulary Size:")
print(len(tokenizer.word_index) + 1)