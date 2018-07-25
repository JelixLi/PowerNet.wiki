## （注：此代码仓库目前的代码是第一版本幂值网络的代码，目前的代码待我重构之后再上传）

### 一.简要思维历程(已自动忽略无用想法)
初始想法：使用幂值网络，即对所有的权重向最接近的2的K次幂近似，以移位操作代替原来的乘法
操作，实际操作时，浮点数不可移位，所以实际是用低比特的加减运算代替了乘法运算，实验结果显示速
度提升不明显，且容易发生运算溢出，遂放弃。

好了，现在开始正式历程。
    
First，先来说说[Xnor-Net]( https://arxiv.org/pdf/1603.05279.pdf)，算法的思想是
将原来全精度的权重只用1bit来表示,且引入了近似系数,以此将原来的乘法运算变成了xnor运算,同时
大大减小了矩阵维度(详见论文).我们的算法框架便是基于此.
目前深度神经网络卷积层的计算方式是将输入进行im2col操作,然后与权重进行矩阵乘法得到输出,
那么什么是im2col? 请参见[im2col](https://blog.csdn.net/mrhiuser/article/details/52672824).
         
好了,假设你现在已经完全知道im2col的原理了,但是我们的网络是个bit的网络,那么我们的im2col
也必然是bit-im2col了,如下图.

![1](https://github.com/JelixLi/PowerNet/blob/master/IMG_20180708_214129.jpg)

可见,使用xnor算法可有32倍极致加速,但是为了精度的提高,不得不做一些改进.

xnor是对于一整层所有通道的权重只有一个误差参数,所以我们改进一下,对于每个通道的权重都单独使用
一个误差参数.我们先假设kernel的大小是3X3,也就是一共有9个数,若我们每一个3X3的kernel都用一
个误差参数近似,我们就得每9个bit进行一次乘法,但是实际实现中只有8,16,32bit,所以我们稍微改变
一下卷积核的形状.如下图.

![2](https://github.com/JelixLi/PowerNet/blob/master/IMG_20180708_215637.jpg)
    
可见,使用这种方法,假设原始维度为K,那么总bit数为K*32,假设我们用1bit近似原来的32bit的数,那么
我们现在的总bit数就只有K个,从上面的图片可以知道一个卷积核有8个数,我们也就得到了一个卷积核占用
8bit,所以最终我们的矩阵维度变成了K/8,也就是说可以有8倍的加速.同理可验证当每个数使用2bit或者
4bit近似时维度同样减少8倍.

注意,这里所指的矩阵的维度并不是真正意义上的维度,而是指实际代码中的矩阵的维度,就比如程序中最小单
位是一个字节,也就是说一个字节对应访存一次,运算一次,可以看成是常数时间,而我们经过bit化之后,因为
一个字节对应8个bit,所以访存一次,运算一次实际上解决了8个数.下面有一个实际的例子帮助理解具体过程.
![4](https://github.com/JelixLi/PowerNet/blob/master/IMG_20180710_012558.jpg)
首先,先对kernel进行im2col
![5](https://github.com/JelixLi/PowerNet/blob/master/IMG_20180710_012529.jpg)
接下来,再对输入im2col
![6](https://github.com/JelixLi/PowerNet/blob/master/IMG_20180710_012513.jpg)
![7](https://github.com/JelixLi/PowerNet/blob/master/IMG_20180710_012451.jpg)
现在便是如何近似的问题,我们可以考虑用1bit,优化方程和[here](https://arxiv.org/pdf/1603.05279.pdf)
一样,也可以用2bit,优化方法见此[here](https://arxiv.org/pdf/1605.04711.pdf).

目前网络模型选的是SqueezeNet,只有1X1和3X3的卷积,为了保证精度,目前1X1的卷积不进行bit量化.
    
为了利用GPU，重新设计网络模型如下
![img11](https://github.com/JelixLi/PowerNet/blob/master/IMG_20180723_183113.jpg)
![img12](https://github.com/JelixLi/PowerNet/blob/master/IMG_20180723_190246.jpg)
另外的一些可能有用的想法:
         使用权重剪枝的方法将矩阵变成稀疏矩阵
         参考[here](https://arxiv.org/pdf/1702.03044.pdf),实现分组训练

另外,矩阵乘法针对cache的优化算法,以及程序中的一些优化技巧参见此:
         https://www.leiphone.com/news/201704/Puevv3ZWxn0heoEv.html
         还有这篇论文https://www.cs.utexas.edu/users/pingali/CS378/2008sp/papers/gotoPaper.pdf
    