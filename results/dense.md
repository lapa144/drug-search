# BM25 и dense на общем пуле

Взяли объединение топ-10 двух методов для 25 запросов, всего 419 пар до реранкинга.
Для документов без оценки берём 0. AP и RR считаем по полной выдаче при rel ≥ 1.
В [отчёте CP2](bm25.md) учитывались только первые десятки BM25.

| Метод | nDCG@10 | MAP | MRR |
| --- | ---: | ---: | ---: |
| BM25 | 0.7518 | 0.6967 | 0.8602 |
| Dense | 0.8771 | 0.8068 | 0.9657 |
| Разница dense − BM25 | +0.1253 | +0.1100 | +0.1056 |

## Два лексических несовпадения

- **q9**. Запрос содержит `dizzy`, в инструкциях встречается `dizziness`. nDCG@10 для BM25 и dense соответственно 0.0000 и 1.0000.
- **q21**. Вместо `trimester` срок в инструкциях может быть указан в неделях. nDCG@10 для BM25 и dense соответственно 0.0000 и 1.0000.

## По запросам

| qid | Запрос | BM25 nDCG@10 | AP | RR | Dense nDCG@10 | AP | RR |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | ibuprofen warfarin interaction | 1.0000 | 0.9244 | 1.0000 | 0.9537 | 0.8162 | 1.0000 |
| 2 | Can I drink grapefruit juice while taking simvastatin? | 1.0000 | 1.0000 | 1.0000 | 0.2032 | 0.3104 | 0.1429 |
| 3 | How far apart should I take levothyroxine and calcium supplements? | 1.0000 | 0.7918 | 1.0000 | 1.0000 | 0.8123 | 1.0000 |
| 4 | sertraline and tramadol together | 0.8304 | 0.5102 | 1.0000 | 0.5821 | 0.6671 | 1.0000 |
| 5 | Benadryl and alcohol | 0.6909 | 0.3225 | 1.0000 | 0.6934 | 0.6421 | 1.0000 |
| 6 | lisinopril cough | 0.5674 | 0.7047 | 1.0000 | 1.0000 | 0.7358 | 1.0000 |
| 7 | Why do I get diarrhea when I take metformin? | 0.7333 | 0.7895 | 1.0000 | 0.5821 | 0.7145 | 1.0000 |
| 8 | rash after taking amoxicillin | 1.0000 | 0.7779 | 1.0000 | 1.0000 | 0.7470 | 1.0000 |
| 9 | Can gabapentin make me dizzy? | 0.0000 | 0.0702 | 0.0164 | 1.0000 | 1.0000 | 1.0000 |
| 10 | muscle pain on atorvastatin | 1.0000 | 0.8694 | 1.0000 | 0.8263 | 0.7289 | 1.0000 |
| 11 | What is sumatriptan used for? | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 12 | eye drops for itchy eyes from allergies | 0.3649 | 0.5538 | 1.0000 | 0.9840 | 0.6715 | 1.0000 |
| 13 | nicotine patches to quit smoking | 1.0000 | 0.9573 | 1.0000 | 1.0000 | 0.9866 | 1.0000 |
| 14 | eczema cream | 0.6834 | 0.4420 | 1.0000 | 0.7517 | 0.7599 | 1.0000 |
| 15 | What can I take for frequent heartburn? | 1.0000 | 0.7966 | 1.0000 | 1.0000 | 0.8419 | 1.0000 |
| 16 | children's Tylenol dosage by weight | 0.6382 | 0.5653 | 0.3333 | 0.9823 | 1.0000 | 1.0000 |
| 17 | How many hours should I wait between doses of naproxen? | 1.0000 | 0.9336 | 1.0000 | 1.0000 | 0.9003 | 1.0000 |
| 18 | How long can I take over-the-counter omeprazole? | 0.5821 | 0.8995 | 1.0000 | 0.9487 | 0.8196 | 1.0000 |
| 19 | How many sprays of fluticasone should I use in each nostril? | 1.0000 | 1.0000 | 1.0000 | 0.8643 | 0.8754 | 1.0000 |
| 20 | amoxicillin dose adjustment in severe renal impairment | 0.5674 | 0.9324 | 1.0000 | 1.0000 | 0.8614 | 1.0000 |
| 21 | ibuprofen in the third trimester of pregnancy | 0.0000 | 0.0479 | 0.0115 | 1.0000 | 1.0000 | 1.0000 |
| 22 | Can I use a nasal decongestant if I have high blood pressure? | 1.0000 | 0.7190 | 1.0000 | 1.0000 | 0.8029 | 1.0000 |
| 23 | metformin contraindications | 0.8650 | 0.7705 | 1.0000 | 0.7183 | 0.7493 | 1.0000 |
| 24 | Can I take sildenafil if I use nitroglycerin for chest pain? | 1.0000 | 0.8918 | 1.0000 | 0.8376 | 0.8718 | 1.0000 |
| 25 | Which cold medicines should I avoid while taking an MAOI? | 0.2727 | 0.1484 | 0.1429 | 1.0000 | 0.8548 | 1.0000 |
