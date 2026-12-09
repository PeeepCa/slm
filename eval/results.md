# Mishka evaluation

Greedy decoding, repetition penalty 1.1. RAG = top-2 chunks from Simple English Wikipedia (SQLite FTS5).

## Fact questions: correct answers out of 8

| Model | Closed-book | With RAG |
| --- | --- | --- |
| mishka-33m | 2 | 4 |
| mishka-135m | 3 | 7 |
| mishka-135m-grounded | 3 | 3 |
| mishka-135m-v2 | 3 | 3 |

## mishka-33m

| Question | Closed-book | With RAG |
| --- | --- | --- |
| What is the capital of France? | ❌ The capital of France is France. It is a part of the United Kingdom, and it has been around for over 100 years. The country is known for its rich history, with  … | ✅ The capital of France is Paris. |
| Who wrote Romeo and Juliet? | ✅ I do not have personal opinions or beliefs. however, i can provide information on the subject. shakespeare is a poet who has written extensively in literature a … | ❌ Romeo and Juliet (1955 movie): Romeo and Juliet (1955 movie): Romeo and Juliet (1955 movie): Romeo and Juliet (1955 movie): Juliet and Juliet (1955 movie): Juli … |
| In what year did World War II end? | ❌ The war was a period of great political and social upheaval in the United States. The war ended with the signing of the Treaty of Versailles, which ended the wa … | ✅ World War II ended in 1945. |
| What is the largest planet in the Solar System? | ❌ The largest planet in the solar system is Ceres, which is a dwarf planet. It has a diameter of 10,000 km and is estimated to be around 250 million years old. Th … | ✅ The largest planet in the Solar System is Jupiter. It is the fifth planet from the Sun. Jupiter is a gas giant because it is so large, and made mainly of gas. T … |
| What gas do plants take in for photosynthesis? | ✅ Plants take in the form of algae, which are tiny living organisms that live in the Earth's atmosphere. They use their cells to grow and convert sunlight into en … | ❌ The question asks about the gas exchange of gases or gas exchange. |
| Who painted the Mona Lisa? | ❌ The Mona Lisa is a beautiful and colorful woman who has been painting the Mona Lisa for over 10 years. She has painted many different colors, from bright pink t … | ❌ The Mona Lisa is a beautiful and beautiful portrait of Mona Lisa. |
| What is the boiling point of water in Celsius? | ❌ The boiling point of water in Celsius (C) is approximately 1.253796847233333333333333333333333333333333333333333333333333333333333333333333333333333333333333333 … | ✅ The boiling point of water in Celsius is approximately 100°C. |
| What is the capital of Japan? | ❌ I do not have access to current information or current events. however, i can provide you with some general information about the capital of japan: japan is a c … | ❌ The capital of Japan is Japan. |

| Type | Prompt | Answer |
| --- | --- | --- |
| Reasoning | Sara has 12 apples. She gives 5 to Tom and buys 3 more. How many apples does she have? | To solve this problem, we need to determine the value of x, which represents the number of apples Sara has after giving 5 apples to Tom. Let's break down the information given: Number of apples Sara has: 12 Number of apples Tom has: 5 Number of apples Tom has: 3 We can set up the equation as follows … |
| Reasoning | A train travels 60 km in one hour. How far does it travel in 3 hours? | To find the distance traveled by the train, we need to convert the time taken for the train to complete one full cycle of 60/12 = 4 hours. First, let's calculate the total distance traveled by the train: Distance = Speed * Time = 60 km / 2 hours = 80 km Now, we can use the formula for distance: dist … |
| Code | Write a Python function that reverses a string. | def reverse_string(str): return str[::-1] def reverse_string(str, str): return str[::-1] def reverse_string(str, str): return str[::-1] def reverse_string(str, str): return str[::-1] def reverse_string(str, str): return str[::-1] def reverse_string(str, str): return str[::-1] def reverse_string(str, … |
| Code | Write a Python function is_even(n) that returns True if n is even. | def odd_even(n): return False # Example usage: print(odd_even(n)) ``` In this code, the `odd` function takes an integer `n` as input and returns 0 if it is even. The function then iterates through each element of the input array using a for loop. If the current element is not equal to 0, it means th … |
| Instruction | List three fruits. | 1. Apples, bananas, and oranges 2. Bananas, strawberries, and grapes 3. Pomegranate, papaya, and mango 4. Pineapple, pineapple, and kiwi 5. Cherry, cherry, and kiwi 6. Rosemary, red onion, and parsley 7. Peach, lime juice, and lime juice 8. Green tea, tea, and coffee grounds 9. Rosemary, red onion,  … |
| Instruction | Summarize in one sentence: The Moon is Earth's only natural satellite. It orbits Earth abo … | The Moon is a planet with a total of 100,000 solar masses. |
| Story | Write a very short story about a cat. | Once upon a time, there was a little girl named Lily. She loved to play with her toys and explore the world around her. One day, she found a big box in the park. It was so small and shiny! But then, Lily's mom came over and said, "Lily, can I have more?" Her mom smiled and said, "Of course, let me h … |
| Grounding | Context: The domestic cat is a small carnivorous mammal. Cats are often kept as pets and a … | The Eiffel Tower was built in 1920, but it wasn't until the 1930s that it became a symbol of the American Revolution. |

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

## mishka-135m-grounded

| Question | Closed-book | With RAG |
| --- | --- | --- |
| What is the capital of France? | ❌ The capital of France is Saint-Germain-des-Prussian. | ✅ The capital of France is Paris. |
| Who wrote Romeo and Juliet? | ❌ Romeo and Juliet are two of the most famous and beloved characters in literature. They were both born on December 14th, 1503, in Stratford, England. Their fathe … | ❌ Galina Ulanova |
| In what year did World War II end? | ❌ World War II ended in 1935 when the United States entered World War I. | ✅ 1945 |
| What is the largest planet in the Solar System? | ✅ The largest planet in the Solar System is Jupiter. | ❌ The context does not say. |
| What gas do plants take in for photosynthesis? | ✅ Plants take in carbon dioxide from the air and store it in their cells. They also use sunlight to make sugars, which are used as energy sources for the plant. | ❌ The context does not say. |
| Who painted the Mona Lisa? | ❌ The Mona Lisa is a painting by Pablo Picasso. It was painted in 1876 and is considered one of the most famous paintings ever made. The painting depicts the life … | ❌ The Mona Lisa is the best known painting in the world. |
| What is the boiling point of water in Celsius? | ❌ The boiling point of water in Celsius is 0 degrees Celsius. | ✅ The boiling point of water in Celsius is 100° Celsius or 212° Fahrenheit. |
| What is the capital of Japan? | ✅ The capital of Japan is Tokyo. | ❌ The context does not say. |

| Type | Prompt | Answer |
| --- | --- | --- |
| Reasoning | Sara has 12 apples. She gives 5 to Tom and buys 3 more. How many apples does she have? | Tom has 12 apples, so he gives away 5 apples. Tom then gives away 3 apples, so he now has 12 + 3 = 14 apples. Therefore, Sara has 14 apples. #### 14 The answer is: 14 |
| Reasoning | A train travels 60 km in one hour. How far does it travel in 3 hours? | To find out how far the train travels in 3 hours, we can use the formula: Distance = Speed * Time. Let's break down this problem step by step: 1. We know that the train travels 60 km in one hour. 2. To find out how far it travels in 3 hours, we need to multiply the speed (60 km/hour) by the time (3  … |
| Code | Write a Python function that reverses a string. | def reverse_string(s): return s[::-1] print(reverse_string("Hello World!"); |
| Code | Write a Python function is_even(n) that returns True if n is even. | def is_even(n): return (n % 2 == 0) == 0 |
| Instruction | List three fruits. | 1. Apples 2. Bananas 3. Oranges 4. Oranges 5. Apples 6. Apples 7. Oranges 8. Oranges 9. Oranges 10. Oranges |
| Instruction | Summarize in one sentence: The Moon is Earth's only natural satellite. It orbits Earth abo … | The Moon is Earth's only natural satellite. It orbits Earth about every 27 days and its gravity causes the ocean tides. |
| Story | Write a very short story about a cat. | Once upon a time, there was a cat named Max. Max loved to play with his friends in the park. One day, Max saw a big dog running around and he wanted to join him. He ran as fast as he could and started to run. Max's friend, a little girl named Lily, came over to play with him. She said, "Max, can you … |
| Grounding | Context: The domestic cat is a small carnivorous mammal. Cats are often kept as pets and a … | 1800 |

## mishka-135m-v2

| Question | Closed-book | With RAG |
| --- | --- | --- |
| What is the capital of France? | ❌ The capital of France is Saint-Germain-des-Prussian. | ✅ The capital of France is Paris. |
| Who wrote Romeo and Juliet? | ❌ Romeo and Juliet are two of the most famous and beloved characters in literature. They were both born on December 14th, 1503, in Stratford, England. Their fathe … | ❌ Galina Ulanova |
| In what year did World War II end? | ❌ World War II ended in 1935 when the United States entered World War I. | ✅ 1945 |
| What is the largest planet in the Solar System? | ✅ The largest planet in the Solar System is Jupiter. | ❌ The context does not say. |
| What gas do plants take in for photosynthesis? | ✅ Plants take in carbon dioxide from the air and store it in their cells. They also use sunlight to make sugars, which are used as energy sources for the plant. | ❌ The context does not say. |
| Who painted the Mona Lisa? | ❌ The Mona Lisa is a painting by the artist, and it was created in 1963. | ❌ The Mona Lisa is the best known painting in the world. |
| What is the boiling point of water in Celsius? | ❌ The boiling point of water in Celsius is 0 degrees Celsius. | ✅ The boiling point of water in Celsius is 100° Celsius or 212° Fahrenheit. |
| What is the capital of Japan? | ✅ The capital of Japan is Tokyo. | ❌ The context does not say. |

| Type | Prompt | Answer |
| --- | --- | --- |
| Reasoning | Sara has 12 apples. She gives 5 to Tom and buys 3 more. How many apples does she have? | Tom has 12 apples, so he gives away 5 apples. Tom then gives away 3 apples, so he now has 12 + 3 = 14 apples. Therefore, Sara has 14 apples. #### 14 The answer is: 14 |
| Reasoning | A train travels 60 km in one hour. How far does it travel in 3 hours? | To find out how far the train travels in 3 hours, we can use the formula: Distance = Speed * Time. Let's break down this problem step by step: 1. We know that the train travels 60 km in one hour. 2. To find out how far it travels in 3 hours, we need to multiply the speed (60 km/hour) by the time (3  … |
| Code | Write a Python function that reverses a string. | def reverse_string(s): return s[::-1] print(reverse_string("Hello, World!")) |
| Code | Write a Python function is_even(n) that returns True if n is even. | def is_even(n): return (n % 2 == 0) == 0 |
| Instruction | List three fruits. | 1. Apples 2. Bananas 3. Oranges 4. Oranges 5. Apples 6. Apples 7. Oranges 8. Apples |
| Instruction | Summarize in one sentence: The Moon is Earth's only natural satellite. It orbits Earth abo … | The Moon is Earth's only natural satellite. It orbits Earth about every 27 days and its gravity causes the ocean tides. |
| Story | Write a very short story about a cat. | Once upon a time, there was a cat named Max. Max loved to play with his friends in the park. One day, Max saw a big dog running around and he wanted to join him. He ran as fast as he could and started to run. Max's friend, a little girl named Lily, came over to play with him. She said, "Max, can you … |
| Grounding | Context: The domestic cat is a small carnivorous mammal. Cats are often kept as pets and a … | 1800 |
