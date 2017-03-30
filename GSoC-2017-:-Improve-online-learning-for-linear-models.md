## Sub-org
Scikit-learn  
## Student Info
Python is my favorite develop language and I am willing to make my own contributing to community. I majored in math in college and I am familiar with machine learning algorithms and their mathematical derivation.  
* **Name:** Yizheng Zhao  
* **Resume:** <https://s3.amazonaws.com/yizheng/resume.pdf>  
* **Email:** yizhengz@andrew.cmu.edu  
* **Telephone:** +1 408 431 2414  
* **Time Zone:** PDT (UTC -7)  
* **University:** Carnegie Mellon University  
* **Major:** Software Engineering
* **Expected Graduation Date:** Dec 1027  
* **Degree:** Master  
## Code Sample
<https://github.com/YizhengZHAO/code_sample>
## Project Info
#### Proposal Title
scikit-learn Improve online learning for linear models
#### Proposal Abstract 
* **Add the multinomial logistic loss to the SGD**  
Implement the loss function in sgd_fast.*  
Add new features in stochastic_gradient.py  
* **Add AdaGrad and Adam and do benching**  
Add new learning_rate types in sgd_fast.* and do benching  
* **Add a tool to set the learning rate on a few epochs**
#### Multinomial Logistic Regression
Multinomial logistic regression is used when the dependent variable in question is nominal (equivalently categorical, meaning that it falls into any one of a set of categories which cannot be ordered in any meaningful way) and for which there are more than two categories.  
The following function:  
![](https://wikimedia.org/api/rest_v1/media/math/render/svg/1b7ce5f0548f34aa775aa0aa8005bf6d85e30627)  
is referred to as the softmax function. The reason is that the effect of exponentiating the values ![](https://wikimedia.org/api/rest_v1/media/math/render/svg/737e02a5fbf8bc31d443c91025339f9fd1de1065) is to exaggerate the differences between them. As a result, ![](https://wikimedia.org/api/rest_v1/media/math/render/svg/dd88a19a2df19dec43af235df7a749078c2fcf30) will return a value close to 0 whenever ![](https://wikimedia.org/api/rest_v1/media/math/render/svg/6d2b88c64c76a03611549fb9b4cf4ed060b56002) is significantly less than the maximum of all the values, and will return a value close to 1 when applied to the maximum value, unless it is extremely close to the next-largest value. Thus, the softmax function can be used to construct a weighted average that behaves as a smooth function (which can be conveniently differentiated, etc.) and which approximates the indicator function  
![](https://wikimedia.org/api/rest_v1/media/math/render/svg/da78c81986705133e05119dc93b8aa43f2491576)  
Thus, we can write the probability equations as  
![](https://wikimedia.org/api/rest_v1/media/math/render/svg/e693e7f63e6e4a7d54673c8a29b8c675e7148c03)  
The softmax function thus serves as the equivalent of the logistic function in binary logistic regression.  
#### AdaGrad
AdaGrad is a modified stochastic gradient descent with per-parameter learning rate, first published in 2011. Informally, this increases the learning rate for more sparse parameters and decreases the learning rate for less sparse ones. This strategy often improves convergence performance over standard stochastic gradient descent in settings where data is sparse and sparse parameters are more informative. Examples of such applications include natural language processing and image recognition. It still has a base learning rate η, but this is multiplied with the elements of a vector {Gj,j} which is the diagonal of the outer product matrix.  
![](https://wikimedia.org/api/rest_v1/media/math/render/svg/2312c7e8aef5aa986ec4ce3ce6118a9b50ebaa23)  
where ![](https://wikimedia.org/api/rest_v1/media/math/render/svg/5faf91d08a3415dc6ea1704ddf50ca0f402ae4be), the gradient, at iteration τ. The diagonal is given by  
![](https://wikimedia.org/api/rest_v1/media/math/render/svg/8c8738214f6aa3141dc3f25da1e7843faabb8c08)  
This vector is updated after every iteration. The formula for an update is now  
![](https://wikimedia.org/api/rest_v1/media/math/render/svg/db45efc1396cbbc3f38545f1eb777fd2f5f57400)  
or, written as per-parameter updates,  
![](https://wikimedia.org/api/rest_v1/media/math/render/svg/a8d640473059bfe0dc38c84dee53b3354d64ca34)  
Each {G(i,i)} gives rise to a scaling factor for the learning rate that applies to a single parameter wi. Since the denominator in this factor, ![](https://wikimedia.org/api/rest_v1/media/math/render/svg/5ddc93945631d9b3ec160abcdc0644fc5974ad79) is the ℓ2 norm of previous derivatives, extreme parameter updates get dampened, while parameters that get few or small updates receive higher learning rates.  
While designed for convex problems, AdaGrad has been successfully applied to non-convex optimization.  
#### Adam
Adam is an update to the RMSProp optimizer. In this optimization algorithm, running averages of both the gradients and the second moments of the gradients are used. Given parameters ![](https://wikimedia.org/api/rest_v1/media/math/render/svg/b9c6a224b683255861bac714bbe9ee10ee332d5b) and a loss function ![](https://wikimedia.org/api/rest_v1/media/math/render/svg/0d5697e3f8a32382c580064ecf3a2753ec9c9bc1), where ![](https://wikimedia.org/api/rest_v1/media/math/render/svg/65658b7b223af9e1acc877d848888ecdb4466560) indexes the current training iteration (indexed at  1), Adam's parameter update is given by:  
![](https://wikimedia.org/api/rest_v1/media/math/render/svg/e388b9155519b8769930b3764f4dadc20eb593b8)  
![](https://wikimedia.org/api/rest_v1/media/math/render/svg/034d5652b502094ab7f58f95a383e0ec41de5b77)  
![](https://wikimedia.org/api/rest_v1/media/math/render/svg/04503cc845e3aeeab05618c695d842d1d61d8206)  
![](https://wikimedia.org/api/rest_v1/media/math/render/svg/8a71621d7af16548f96d8fe5c8901002740bbdfc)  
![](https://wikimedia.org/api/rest_v1/media/math/render/svg/ce4228d9245b5e4391519d96d6235e32cd3f7e6f)  
where ![](https://wikimedia.org/api/rest_v1/media/math/render/svg/c3837cad72483d97bcdde49c85d3b7b859fb3fd2) is a small number used to prevent division by 0, and ![](https://wikimedia.org/api/rest_v1/media/math/render/svg/eeeccd8b585b819e38f9c1fe5e9816a3ea01804c) and ![](https://wikimedia.org/api/rest_v1/media/math/render/svg/8d30285b40d7488ae6caef3beb7106142869fbea) are the forgetting factors for gradients and second moments of gradients, respectively.  
#### Learning Rate Schedule
Adapting the learning rate for your stochastic gradient descent optimization procedure can increase performance and reduce training time.  
The simplest and perhaps most used adaptation of learning rate during training are techniques that reduce the learning rate over time. These have the benefit of making large changes at the beginning of the training procedure when larger learning rate values are used, and decreasing the learning rate such that a smaller rate and therefore smaller training updates are made to weights later in the training procedure.
## Timeline
#### Community Bonding Period May 05 - May 29
* Setup environment and warmup  
* Familiarize with the code and the community  
* Familiarize with the documentation and test system used  
* Familiarize with the Cython
* Use scikit-learn build a machine learning trading algorithm for <https://www.quantiacs.com/> just for fun:)  
#### Week 1 May 30 - June 5
Review math equation of multinomial logistic loss and design implementation  
#### Week 2-4 June 6 - June 26
Implement multinomial logistic loss function with Cython  
#### Week 5 June 27 - July 5
Test multinomial logistic regression using variety of data sets and document

#### Week 6 July 5 - July 10
Implement and test AdaGrad with Cython  
#### Week 7 July 11 - July 17
Implement and test Adam with Cython
#### Week 8-9 July 18 - July 31
Benching and document  

#### Week 10 Aug 1 - Aug 7
Develop learning rate schedule tool  
#### Week 11 Aug 8 - Aug 14
Testing and document learning rate schedule tool  
#### Week 12-13 Aug 15 - Aug 28
Further refine tests and documentation for the whole project  
