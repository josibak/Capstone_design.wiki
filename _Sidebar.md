# PEFT
사전에 학습된 대규모 모델을 미세 조정하는데 효율적인 방법 제공
저역행렬 적응(LoRA)과 같은 재매개화 방법 사용 - 학습가능한 매개변수의 수를 줄이는것이 효율적

### LoRA(low Rank Adaptaion)
- 미세 조정을 위한 효율적인 방법
- 사전 학습된 모델의 각 층에서 사용되는 가중치 행렬을 저위계분해 - 적은 수의 학습 가능한 매개변수를 사용해 모델을 효과적으로 조정
  - LoRA는 각 층의 가중치 행렬을 저위계 행렬로 분해하여 더 작은 랭크를 갖는 두 개의 행렬로 근사

## Train
1. 각 PEFT method는 PeftConfig class에 중요 parameter들이 저장.<br/>
2. LoRA로 훈련하려면 LoraConfig class 로드 및 생성하여 매개변수 지정 
```
from peft import LoraConfig, TaskType

peft_config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, inference_mode=False, r=8, lora_alpha=32, lora_dropout=0.1)
```
> task_type : the task to train for (sequence-to-sequence language modeling in this case)<br/>
inference_mode : whether you’re using the model for inference or not<br/>
r : the dimension of the low-rank matrices<br/>
lora_alpha : the scaling factor for the low-rank matrices<br/>
lora_dropout : the dropout probability of the LoRA layers

3. 

