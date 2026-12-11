# Mishka evaluation

Greedy decoding, repetition penalty 1.1. RAG = top-2 chunks from Simple English Wikipedia (SQLite FTS5).

## Fact questions: correct answers out of 8

| Model | Closed-book | With RAG |
| --- | --- | --- |
| mishka-135m | 3 | 7 |
| mishka-135m-v3 | 3 | 3 |
| mishka-135m-math | 4 | 7 |

## mishka-135m

| Question | Closed-book | With RAG |
| --- | --- | --- |
| What is the capital of France? | ❌ The capital of France is Saint-Germain-des-Prussian. | ✅ The capital of France is Paris. |
| Who wrote Romeo and Juliet? | ❌ Romeo and Juliet were both famous playwrights who lived in the 14th century. They were known for their love of literature, which was a form of poetry that was w … | ❌ Luke and Juliet. |
| In what year did World War II end? | ✅ World War II ended in 1945, when the United States entered World War I. | ✅ World War II ended in 1945. |
| What is the largest planet in the Solar System? | ✅ The largest planet in the Solar System is Jupiter, which is the fifth-largest planet in the solar system. | ✅ The largest planet in the Solar System is Jupiter. |
| What gas do plants take in for photosynthesis? | ❌ Plants take in oxygen from the air and water to produce glucose, a form of energy that is essential for cellular respiration. This process is called respiration … | ✅ Plants take in carbon dioxide and oxygen from the atmosphere. |
| Who painted the Mona Lisa? | ❌ The Mona Lisa is a painting by Pablo Picasso. It was created in 1903 and is considered one of the most famous works of art in history. The painting depicts a wo … | ✅ The Mona Lisa is a beautiful and famous painting in the world. It is said to have been created by Leonardo da Vinci during the Renaissance in Florence, Italy. T … |
| What is the boiling point of water in Celsius? | ❌ The boiling point of water in Celsius is 0 degrees Celsius. | ✅ The boiling point of water in Celsius is 100° Celsius or 212° Fahrenheit. |
| What is the capital of Japan? | ✅ The capital of Japan is Tokyo, which is located in the city of Hiroshima. | ✅ The capital of Japan is Tokyo. |

| Type | Prompt | Answer |
| --- | --- | --- |
| Reasoning | Sara has 12 apples. She gives 5 to Tom and buys 3 more. How many apples does she have? | Sara has 12 - 5 = 9 apples. Tom has 12 + 3 = 14 apples. Sara then gives away 5 apples, so she has 14 - 5 = 10 apples left. She then buys 3 more apples, so she has 10 + 3 = 13 apples. Therefore, Sara has 13 apples. #### 13 The answer is: 13 |
| Reasoning | A train travels 60 km in one hour. How far does it travel in 3 hours? | To find the distance traveled by the train, we can use the formula: Distance = Speed × Time In this case, the speed is 60 km/h and the time is 3 hours. So, the total distance traveled is 60 km + 60 km/h = 120 km. The answer is: 120 |
| Code | Write a Python function that reverses a string. | def reverse_string(s): return s[::-1] == s[::-2] def reverse_string(s): return reversed_string(s[::-1]) def reverse_string(s): return reversed_string(s[::-1]) def reverse_string(s): return reversed_string(s[::-1]) def reverse_string(s): return reversed_string(s[::-1]) def reverse_string(s): return r … |
| Code | Write a Python function is_even(n) that returns True if n is even. | def is_even(n): return True if n == 0: print("The number is even") else: print("The number is not even") if n == 1: print("The number is divisible by 2") else: print("The number is not divisible by 3") if n == 2: print("The number is divisible by 4") else: print("The number is not divisible by 5") i … |
| Instruction | List three fruits. | 1. Apples - Apples are a staple food in many parts of the world, and they have been used for centuries as a symbol of wealth and prosperity. 2. Bananas - Bananas are an important part of many cultures around the world, and they are often used to make bread or cakes. 3. Cherries - Cherries are a popu … |
| Instruction | Summarize in one sentence: The Moon is Earth's only natural satellite. It orbits Earth abo … | The Moon is Earth's only natural satellite, and it orbits Earth about every 27 days and its gravity causes the ocean tides. |
| Story | Write a very short story about a cat. | Once upon a time, there was a little girl named Lily who loved to play outside in the park. One day, she saw a big, scary cat with a long tail and a loud roar. She ran over to see what was happening and asked her mom if they could help. Her mom said yes, but Lily didn't want to share her home with a … |
| Grounding | Context: The domestic cat is a small carnivorous mammal. Cats are often kept as pets and a … | The Eiffel Tower was built in 1876 by the French architect, Pierre-Auguste Renoir. The tower was designed to be a symbol of Paris and was completed in 1903. |

## mishka-135m-v3

| Question | Closed-book | With RAG |
| --- | --- | --- |
| What is the capital of France? | ❌ The capital of France is Saint-Germain-des-Prussian. | ✅ The capital of France is Paris |
| Who wrote Romeo and Juliet? | ❌ Romeo and Juliet are two of the most famous and beloved characters in literature. They were both born on December 10th, 1492, in Stratford, England. Their fathe … | ❌ Galina Ulanova |
| In what year did World War II end? | ❌ World War II ended in 1939 | ✅ 1945 |
| What is the largest planet in the Solar System? | ✅ The largest planet in the Solar System is Jupiter. | ❌ The context does not say. |
| What gas do plants take in for photosynthesis? | ✅ Plants take in carbon dioxide from the air and store it in their cells. They also use water to make sugars, which are used as energy sources for the plant. | ❌ carbohydrates |
| Who painted the Mona Lisa? | ❌ The Mona Lisa is a painting by Pablo Picasso. It was painted in 1869 and is considered one of the most famous paintings in history. The painting depicts the lif … | ❌ The Mona Lisa is the best known painting in the world. |
| What is the boiling point of water in Celsius? | ❌ The boiling point of water in Celsius is 0 degrees Celsius. | ✅ 100 |
| What is the capital of Japan? | ✅ The capital of Japan is Tokyo. | ❌ The context does not say. |

| Type | Prompt | Answer |
| --- | --- | --- |
| Reasoning | Sara has 12 apples. She gives 5 to Tom and buys 3 more. How many apples does she have? | ```python apples_given = 12 - 5 + 3 result = apples_given ``` |
| Reasoning | A train travels 60 km in one hour. How far does it travel in 3 hours? | ```python distance = 60 * 1200 result = distance ``` |
| Code | Write a Python function that reverses a string. | def reverse_string(s): return s[::-1] print(reverse_string("Hello, World!")) |
| Code | Write a Python function is_even(n) that returns True if n is even. | def is_even(n): if n == 0: return False else: return True |
| Instruction | List three fruits. | 1. Apples 2. Bananas 3. Oranges 4. Grapes 5. Chips 6. Pineapple |
| Instruction | Summarize in one sentence: The Moon is Earth's only natural satellite. It orbits Earth abo … | The Moon is Earth's only natural satellite, and it orbits Earth about every 27 days. |
| Story | Write a very short story about a cat. | Once upon a time, there was a cat named Max. Max loved to play with his friends in the park. One day, Max's friend came over and saw him playing with his toys. Max wanted to play with his friends too, so he asked his mom if they could play together. His mom said yes! Max played with his friends for  … |
| Grounding | Context: The domestic cat is a small carnivorous mammal. Cats are often kept as pets and a … | 1850s |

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
