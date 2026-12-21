# Mishka evaluation

Greedy decoding, repetition penalty 1.1. RAG = top-2 chunks from Simple English Wikipedia (SQLite FTS5).

## Fact questions: correct answers out of 8

| Model | Closed-book | With RAG |
| --- | --- | --- |
| mishka-135m-chat3 | 3 | 7 |
| mishka-135m-6b | 6 | 5 |
| mishka-135m-6b-math | 3 | 5 |

## mishka-135m-chat3

| Question | Closed-book | With RAG |
| --- | --- | --- |
| What is the capital of France? | ❌ The capital of France is Saint-Germain-des-Prussian. It is located in the heart of the Holy Land and is bordered by the Rhine River. | ✅ The capital of France is Paris. |
| Who wrote Romeo and Juliet? | ❌ Romeo and Juliet were both famous playwrights. They wrote plays that explored themes of love, loss, and the human condition. | ❌ The actors in the movie "Romeo & Juliet" are Victorio, Markus, and David. |
| In what year did World War II end? | ❌ World War II ended in 1935, when the United States entered World War II. | ✅ World War II ended in 1945. |
| What is the largest planet in the Solar System? | ✅ The largest planet in the Solar System is Jupiter, which is 1.5 times the size of Earth and has a diameter of approximately 30,000 miles (82,000 kilometers). | ✅ The largest planet in the Solar System is Jupiter. |
| What gas do plants take in for photosynthesis? | ✅ Plants take in oxygen from the air and store it in their leaves. They also use carbon dioxide to create glucose, a type of sugar that is used by plants to power … | ✅ Plants take in carbon dioxide and oxygen from the atmosphere. |
| Who painted the Mona Lisa? | ❌ The Mona Lisa is a painting by Pablo Picasso. It was created in 1903 and is considered one of the most famous works of art in history. The painting depicts a wo … | ✅ The Mona Lisa is a beautiful and famous painting in Italy. It was painted in oil by Leonardo da Vinci during the Renaissance in Florence, Italy. The painting wa … |
| What is the boiling point of water in Celsius? | ❌ The boiling point of water in Celsius is 0 degrees Celsius. | ✅ The boiling point of water in Celsius is 100° Celsius or 212° Fahrenheit. |
| What is the capital of Japan? | ✅ The capital of Japan is Tokyo, which is located in the city of Kyoto. | ✅ The capital of Japan is Tokyo. |

| Type | Prompt | Answer |
| --- | --- | --- |
| Reasoning | Sara has 12 apples. She gives 5 to Tom and buys 3 more. How many apples does she have? | ```python apples_given = 12 - 5 + 3 result = apples_given ``` |
| Reasoning | A train travels 60 km in one hour. How far does it travel in 3 hours? | ```python distance = 60 time = 1 speed = distance / time result = speed * 3 ``` |
| Code | Write a Python function that reverses a string. | def reverse_string(s): return s[::-1] print(reverse_string("Hello, World!")) # Output: "Hello, World!" |
| Code | Write a Python function is_even(n) that returns True if n is even. | def is_even(n): return (n % 2 == 0) == 0 if n == 1: print("Even number is not divisible by 2") else: print("Even number is not divisible by 3") |
| Instruction | List three fruits. | 1. Apples 2. Bananas 3. Oranges 4. Grapes 5. Chips 6. Pineapples 7. Strawberries 8. Pineapples 9. Peach seeds 10. Pineapples |
| Instruction | Summarize in one sentence: The Moon is Earth's only natural satellite. It orbits Earth abo … | The Moon is Earth's only natural satellite, and it orbits Earth about every 27 days and its gravity causes the ocean tides. |
| Story | Write a very short story about a cat. | Once upon a time, there was a cat named Max. Max loved to play with his toys and run around in the park. One day, he saw a big dog that looked like a cat. Max wanted to pet it, but he didn't know how. He asked his mom if he could go see him. His mom said yes, and they both went to the vet for a chec … |
| Grounding | Context: The domestic cat is a small carnivorous mammal. Cats are often kept as pets and a … | The Eiffel Tower was built in 1864 by the French architect, Gustave Eiffel. It was designed to be a symbol of Paris and was one of the most iconic landmarks in Europe. The tower was constructed using a combination of materials such as wood, stone, and steel, and it was completed in 1907. |

## mishka-135m-6b

| Question | Closed-book | With RAG |
| --- | --- | --- |
| What is the capital of France? | ✅ The capital of France is Paris. | ✅ The capital of France is Paris. |
| Who wrote Romeo and Juliet? | ✅ Romeo and Juliet are two of the most famous romantic plays in history. They were written by a playwright named William Shakespeare, who was known for his witty  … | ❌ The answer to this question is Luke Skywalker. He was a Russian-born actor who directed the film "Romeo & Juliet". |
| In what year did World War II end? | ❌ World War II ended in 1939. | ✅ World War II ended in 1945 with Adolf Hitler as Chancellor of Germany. |
| What is the largest planet in the Solar System? | ✅ The largest planet in the Solar System is Ceres, which is located at a distance of 2.5 million kilometers from the Sun. It is also known as the "Jupiter" becaus … | ✅ The largest planet in the Solar System is Jupiter. |
| What gas do plants take in for photosynthesis? | ✅ Plants take in oxygen from the air through their leaves and stems. They also use carbon dioxide, water, and sunlight to produce glucose (a type of sugar) which  … | ✅ Plants take in carbon dioxide and oxygen through their stomata. This process is called photosynthesis. |
| Who painted the Mona Lisa? | ❌ The Mona Lisa is a painting by Salvador Dalí, which was created in 1903. It depicts the life of a woman named Mona Lisa, who lived in a small village on the out … | ❌ The Mona Lisa is the best known painting in the world. |
| What is the boiling point of water in Celsius? | ✅ The boiling point of water (also known as boiling point) is 100 degrees Celsius. It's a temperature scale that represents the freezing and boiling points of wat … | ❌ The boiling point of water in Celsius is 32°C. |
| What is the capital of Japan? | ✅ The capital of Japan is Tokyo, which is located in the northern part of the country. It is a city that has been inhabited for centuries and is known as the "Cit … | ✅ The capital of Japan is Tokyo. |

| Type | Prompt | Answer |
| --- | --- | --- |
| Reasoning | Sara has 12 apples. She gives 5 to Tom and buys 3 more. How many apples does she have? | If Sara gives 5 apples to Tom, then Tom will have 10 apples. She also bought 3 more apples from Tom, so she now has a total of 12 + 3 = 15 apples. Therefore, Sara has 15 - 3 = 12 apples. #### 12 The answer is: 12 |
| Reasoning | A train travels 60 km in one hour. How far does it travel in 3 hours? | To find the distance traveled by a train in 3 hours, we can use the formula: Distance = Speed * Time. In this case, the speed is 60 km/h and the time is 3 hours. So, the distance traveled in 3 hours would be: Distance = 60 km / 3 hrs = 24 km Therefore, the train travels 24 kilometers in 3 hours. |
| Code | Write a Python function that reverses a string. | def reverse_string(s): return s[::-1] |
| Code | Write a Python function is_even(n) that returns True if n is even. | def is_even(n): return n % 2 == 0 if __name__ == '__main__': n = int(input("Enter an integer: ")) print(is_even(n)) |
| Instruction | List three fruits. | 1. Apples: 20% of the total fruit is apples, and there are 36 apples in total. So, we can say that 20% of the total fruit is apples. |
| Instruction | Summarize in one sentence: The Moon is Earth's only natural satellite. It orbits Earth abo … | The Moon is Earth's only natural satellite, which means it orbits around Earth about every 27 days. |
| Story | Write a very short story about a cat. | Once upon a time, there was a little girl named Lily who loved to play with her toys. One day, she found a big box of different toys and decided to take them home. She put all the toys in one pile and then took out some of the other toys from the box. Lily's mom saw what happened and said, "That's o … |
| Grounding | Context: The domestic cat is a small carnivorous mammal. Cats are often kept as pets and a … | The Eiffel Tower was built in 1879 by French architect Gustave Eiffel, who designed it to be a symbol of France's industrial revolution. The tower was constructed using a combination of materials such as wood, metal, and glass. It was completed in 1883 and was completed with a total length of 240 me … |

## mishka-135m-6b-math

| Question | Closed-book | With RAG |
| --- | --- | --- |
| What is the capital of France? | ❌ The capital of France is Brussels, Belgium. | ✅ The capital of France is Paris. |
| Who wrote Romeo and Juliet? | ❌ The two lovers are not the same. They are a couple who love each other deeply, but they have different personalities and motivations. Romeo is more interested i … | ❌ The answer to this question is Luke Skywalker. He was a Russian-born actor who directed the film "Romeo & Juliet". |
| In what year did World War II end? | ❌ World War II ended in 1939. It was a significant event that changed the course of history for many countries, including Germany and Japan. The war had a profoun … | ✅ In 1945, the United Nations officially declared war on Germany, Austria-Hungary, Russia, France, and the Soviet Union. This event marked the beginning of World  … |
| What is the largest planet in the Solar System? | ✅ The largest planet in the Solar System is Jupiter. It is approximately 1,470 times larger than Earth and has a diameter of about 239,856 miles (450,000 kilomete … | ✅ The largest planet in the Solar System is Jupiter. |
| What gas do plants take in for photosynthesis? | ✅ Plants take in oxygen from the air through their leaves and stems. They also use carbon dioxide (CO2) to produce energy during photosynthesis, which is a proces … | ✅ Plants take in carbon dioxide and oxygen through their stomata. This process is called photosynthesis. |
| Who painted the Mona Lisa? | ❌ The Mona Lisa is a painting by Salvador Dali. It was created in 1903 and depicts the life of a young woman named Mona Lisa, who lived in a small village on the  … | ❌ The Mona Lisa is the best known painting in the world. |
| What is the boiling point of water in Celsius? | ❌ The boiling point of water (°C) can be determined by using the formula: °C = 1.0 * (°F - 32) + 32 In this case, we have a temperature of 45°C and a pressure of  … | ❌ The boiling point of water in Celsius is 32.16°C. |
| What is the capital of Japan? | ✅ The capital of Japan is Tokyo, which is located in the northern part of the country. It is a city that has been inhabited for centuries and is known as the "Cit … | ✅ The capital of Japan is Tokyo. |

| Type | Prompt | Answer |
| --- | --- | --- |
| Reasoning | Sara has 12 apples. She gives 5 to Tom and buys 3 more. How many apples does she have? | ```python apples = 12 given_away = 5 bought = 3 total_apples = apples - given_away + bought result = total_apples ``` |
| Reasoning | A train travels 60 km in one hour. How far does it travel in 3 hours? | ```python speed = 60 time = 3 distance = speed * time result = distance ``` |
| Code | Write a Python function that reverses a string. | def reverse_string(s): return s[::-1] |
| Code | Write a Python function is_even(n) that returns True if n is even. | def is_even(n): return n % 2 == 0 if __name__ == '__main__': n = int(input("Enter an integer: ")) print(is_even(n)) |
| Instruction | List three fruits. | 1. Apples: Apples are a popular fruit in many cultures, and they have been used for food and medicine since ancient times. They are also an important source of protein and fiber. 2. Bananas: Bananas are another popular fruit that is often used as a substitute for apples. They are also a good source  … |
| Instruction | Summarize in one sentence: The Moon is Earth's only natural satellite. It orbits Earth abo … | The Moon is Earth's only natural satellite, which means it orbits around Earth about every 27 days. |
| Story | Write a very short story about a cat. | Once upon a time, there was a little girl named Lily who loved to play with her toys. One day, she found a big box of different toys and decided to give them to her best friend, Max. They played together all day long, but then they realized that their favorite toy was not theirs anymore. Lily's mom  … |
| Grounding | Context: The domestic cat is a small carnivorous mammal. Cats are often kept as pets and a … | The Eiffel Tower was built in 1879 by French architect Gustave Eiffel, who designed it to be a symbol of France's commitment to national pride and cultural heritage. The tower was completed in 1883 and was designed with a sleek design that combined traditional European architecture with modern techn … |
