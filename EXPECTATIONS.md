## RoBERTa random-init
55% accuracy - In the art paper they achieved 68.6% by finetuning. I think that we do not have enough training data for the model to learn useful generalization from scratch. The
test/dev set were also built to be as hard as possible for bert so I don't expect much improvement over project 1.

## RoBERTa finetuning
75% accuracy - RoBERTa performed around 5pp. better on benchmarks like SQuAD and GLUE. It was also trained on more data and the adversarial filtering was not done against RoBERTa, so I expect it to also perfom slightly better here than what was achieved with normal pretrained bert.

## 8B+ llm
72% accuracy - Not sure about llms but since it might or might not be trained on our data it might not fully understand the nuances. But maybe it can still reach similar score to an encoder model due to the larger parameter count and general language understanding with reasoning capabilities.
