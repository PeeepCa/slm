# Mishka evaluation

Greedy decoding, repetition penalty 1.1. RAG = top-2 chunks from Simple English Wikipedia (SQLite FTS5).

## Fact questions: correct answers out of 8

| Model | Closed-book | With RAG |
| --- | --- | --- |
| mishka-135m-math | 4 | 7 |
| mishka-135m-chat3 | 3 | 7 |

## mishka-135m-math

| Question | Closed-book | With RAG |
| --- | --- | --- |
| What is the capital of France? | ❌ The capital of France is Saint-Germain-des-Prussian. | ✅ The capital of France is Paris. |
| Who wrote Romeo and Juliet? | ❌ Romeo and Juliet were both famous playwrights who lived in the 15th century. They were known for their love of literature, which was a form of poetry that was w … | ❌ The movie "Romeo & Juliet" was written by Victor Hugo in 1955. |
| In what year did World War II end? | ✅ World War II ended in 1939, when the United States entered World War I. The war was a long and bloody conflict that lasted from 1939 to 1945. The war was fought … | ✅ World War II ended in 1945. |
| What is the largest planet in the Solar System? | ✅ The largest planet in the Solar System is Jupiter, which is the fifth-largest planet in the solar system. It has a diameter of 138 million kilometers and orbits … | ✅ The largest planet in the Solar System is Jupiter. |
| What gas do plants take in for photosynthesis? | ✅ Plants take in oxygen from the air and use it to create glucose. This process is called respiration, and it occurs through a series of reactions that occur with … | ✅ Plants take in carbon dioxide and oxygen from the atmosphere. |
| Who painted the Mona Lisa? | ❌ The Mona Lisa is a painting by Pablo Picasso. It was created in 1903 and is considered one of the most famous works of art in history. The painting depicts a wo … | ✅ The Mona Lisa is a beautiful and famous painting in the world. It is said to have been created by Leonardo da Vinci during the Renaissance in Florence, Italy. T … |
| What is the boiling point of water in Celsius? | ❌ The boiling point of water in Celsius is 0 degrees Celsius. | ✅ The boiling point of water in Celsius is approximately 100° Celsius or 212° Fahrenheit. |
| What is the capital of Japan? | ✅ The capital of Japan is Tokyo, which is located in the city of Hiroshima. | ✅ The capital of Japan is Tokyo. |

| Type | Prompt | Answer |
| --- | --- | --- |
| Reasoning | Sara has 12 apples. She gives 5 to Tom and buys 3 more. How many apples does she have? | ```python apples_given = 12 - 5 + 3 result = apples_given ``` |
| Reasoning | A train travels 60 km in one hour. How far does it travel in 3 hours? | ```python distance = 60 time = 1 speed = distance / time result = speed * 3 ``` |
| Code | Write a Python function that reverses a string. | def reverse_string(s): return s[::-1] == s[::-2] def reverse_string(s): return reversed_string(s[::-1]) def reverse_string(s): return reversed_string(s[::-1]) def reverse_string(s): return reversed_string(s[::-1]) def reverse_string(s): return reversed_string(s[::-1]) def reverse_string(s): return r … |
| Code | Write a Python function is_even(n) that returns True if n is even. | def is_even(n): return (n % 2 == 0) + 1 if n == 0: print("Even number is not divisible by 2") else: print("Even number is not divisible by 3") if n == 0: print("Yes, n is even.") else: print("No, n is not even.") if n == 1: print("Yes, n is even.") else: print("No, n is not even.") if n == 2: print( … |
| Instruction | List three fruits. | 1. Apples - 10% of the total weight, 25% of the total weight is apples, and 30% of the total weight is oranges. 2. Bananas - 10% of the total weight, 25% of the total weight is bananas, and 40% of the total weight is oranges. 3. Bananas - 10% of the total weight, 25% of the total weight is bananas,  … |
| Instruction | Summarize in one sentence: The Moon is Earth's only natural satellite. It orbits Earth abo … | The Moon is Earth's only natural satellite, and it orbits Earth about every 27 days and its gravity causes the ocean tides. |
| Story | Write a very short story about a cat. | Once upon a time, there was a cat named Tom who lived in a small house with his family. One day, Tom's mom told him that he needed to go to the park for a walk. Tom was so excited and ran towards the park. As he walked, he saw many animals like birds, squirrels, and even a little mouse! He couldn't  … |
| Grounding | Context: The domestic cat is a small carnivorous mammal. Cats are often kept as pets and a … | The Eiffel Tower was built in 1863, and it was completed in 1905. |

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
