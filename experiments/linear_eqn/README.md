# Simple Linear Eqn

Playing around with getting a network that maintains high accuracy despite working with scales not found during training.

### Log 1 (29/12/2026 - 2:30 AM WAT)
Suprisingly, it looks like one neuron in N1 is completely turned off, and the network learned something similar to our original pattern.

The original eqn is 
$$y = 4x_1 + 10x_2 + 15$$

and only in case 2 or case 3 do we have something close.

| L1 Neuron 1 ($z_1$) | L1 Neuron 2 ($z_2$) | Resulting Linear Equation |
| :--- | :--- | :--- |
| Active ($>0$) | Active ($>0$) | $y = 7.2732x_1 + 18.1827x_2 + 24.2289$ |
| Active ($>0$) | Inactive ($\le 0$) | $y = 3.6366x_1 + 9.0911x_2 + 13.9717$ |
| Inactive ($\le 0$) | Active ($>0$) | $y = 3.6366x_1 + 9.0915x_2 + 13.9751$ |
| Inactive ($\le 0$) | Inactive ($\le 0$) | $y = 3.7179$ *(constant)* |

**The result:**\n
Scale 1 (10): 
  - Accuracy: 100.0%
  - Min. Loss: 3.946636198293163e-06
  - Max. Loss 0.014312269876437966

Scale 2 (100):
  - Accuracy: 100.0%
  - Min. Loss: 5.3151782779536916e-05
  - Max. Loss 0.07980314883775463

Scale 3 (1000):
  - Accuracy: 23.2%
  - Min. Loss: 0.0008185946730918658
  - Max. Loss 0.8185792415606556


### Log 2 (29/12/2026 - 1:36 PM WAT)
With 1 ReLU neuron and 1 linear output neuron at the end, we get

$$y=\begin{cases}4.00027309x_{1}+10.00067981x_{2}+14.99990534&\text{if\ }0.91179031x_{1}+2.27947511x_{2}+31.57458431>0\\ -123.52641873&\text{otherwise}\end{cases}$$

