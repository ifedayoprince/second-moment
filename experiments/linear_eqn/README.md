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

### Log 3 (29/12/2026 - 5:32 PM WAT)
Single linear neuron learning the pattern

$$y = 4.00031635x_{1} + 10.00075294x_{2} + 14.99986207$$

## Thoughts (29/12/2026 - 6:52 PM WAT)
The single neuron model worked well, but the tiny errors at scale=1000 exploded causing the accuracy to drop.
- I then tried normalizing inputs and output by dividing by a constant REF.
- I had the script increment REF by factors of 10, then retrain the neuron and evaluate the test sets.
- Remarkably, if REF = 100, the network scored 100% accuracy on scales up to REF*10 (1000)<br/>
This pattern held superconsistently according to our report. 
- Though as noted by Gemini, this is not proof that higher `REF` is better at small scales:<br/>
At Scales 1–3, **`REF = 10^9` actually has ~1.75× *worse* loss than `REF = 10^8`** (`~1.21e-7` vs `~6.89e-8`) <br/>
So there is a max to how high REF can be before scales of 10 for examples becomes 10/1e9 (0.000000010), and errors throw off the loss (e.g. round-off and overflow errors).<br/>
But generally, this naive normalization holds super well. 
We will proceed with using this for the 1D collisions data normalization.

## Thoughts (30/12/2026 - 12:19 AM WAT)
Upon further review of the evaluation function, it looks like the 100% it kept producing was wrong and skewed by REF.<br/>
It computed $|y_{true} - y_{pred}| > 0.1*REF$ rather than $|y_{true} - y_{pred}| > 0.1$ causing large values of REF to throw the comparison off.<br/>
After fixing in evaluation code, the [true report](/experiments/linear_eqn/E001/report-20261230.md) was generated.<br/>
The constant norm doesn't work as well as I thought. At REF = 100, the method breaks once scale 100. Further increases to REF led to diminishing returns overall.<br/>
Clearly there is need to evaluate other methods. Sigh.
