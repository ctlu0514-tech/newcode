import torch
# from torchvision import models
from models.get_model import get_arch


class ResNetFeatureExtractor(torch.nn.Module):
    def __init__(self, pre_trained=False, model_name='resnet34', frozen=False):
        super(ResNetFeatureExtractor, self).__init__()
        self.cnn = get_arch(model_name) 

        # self.cnn.conv1 = torch.nn.Conv3d(1, 64, kernel_size=(7, 7, 7), stride=(2, 2, 2), padding=(3, 3, 3), bias=False)

        self.n_features_out = self.cnn.fc.in_features
        del(self.cnn.fc)

        if frozen:
            for param in self.cnn.parameters():
                param.requires_grad = False

    def forward(self, x):
        x = self.cnn.conv1(x)
        x = self.cnn.bn1(x)
        x = self.cnn.relu(x)
        x = self.cnn.maxpool(x)

        x = self.cnn.layer1(x)
        x = self.cnn.layer2(x)
        x = self.cnn.layer3(x)
        x = self.cnn.layer4(x)

        x = self.cnn.avgpool(x)
        x = torch.flatten(x, 1)  #x单独pse？

        return x

class FeatureFusion(torch.nn.Module):
    def __init__(self, meta_features, model_name, pre_trained=False, frozen=False):
        super(FeatureFusion, self).__init__()

        self.meta_features = meta_features
        self.cnn = ResNetFeatureExtractor(model_name)

        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(512, 1024),
            torch.nn.ReLU(inplace=True),
            torch.nn.Dropout(p=0.25),
            torch.nn.Linear(1024, 512),
            torch.nn.ReLU(inplace=True),
            torch.nn.Dropout(p=0.25),
            torch.nn.Linear(512, 2)
        )

    def forward(self, im, feature = None, meta = None):
        x = self.cnn.forward(im)
        
        if feature is not None:
            x = torch.cat((x, feature), dim=-1) #融合皮层特征？
        feature = x
        
        if meta is not None:
            x = torch.cat((x, meta), dim=-1)# 再融合meta？
        
        linear_input_size = x.size(1)#拼接后的特征向量的维度
        self.classifier[0] = torch.nn.Linear(linear_input_size, 1024).to(im.device)
        x = self.classifier.forward(x)
        
        return x, feature
    
class LearnedFeatureFusion(torch.nn.Module):
    def __init__(self, meta_features, model_name ,mode="add", pre_trained=True, frozen=False):
        super(LearnedFeatureFusion, self).__init__()
        assert mode in ["concat", "multiply", "add"], "mode must be one of ['concat', 'multiply', 'add']"

        self.meta_features = meta_features
        self.mode = mode
# 将该模型的全连接层fc替换为一个新的全连接层，其中全连接层的输入大小为512，输出大小为512，
# 并在输出后添加了一个inplace ReLU函数激活
        self.cnn = ResNetFeatureExtractor(model_name)
        self.cnn.fc = torch.nn.Sequential(
            torch.nn.Linear(512, 512),
            torch.nn.ReLU(inplace=True)
        )
        #元数据特征提取网络
        self.meta_nn = torch.nn.Sequential(
            torch.nn.Linear(self.meta_features, 1024),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(1024, 512),
            torch.nn.ReLU(inplace=True),
        )

        self.classifier = torch.nn.Sequential(
            torch.nn.Dropout(p=0.25),
            torch.nn.Linear(512*2 if self.mode == "concat" else 512, 512),
            torch.nn.ReLU(inplace=True),
            torch.nn.Dropout(p=0.25),
            torch.nn.Linear(512, 2)
        )

    def forward(self, im, feature = None, meta = None):
        x = self.cnn.forward(im)
        #feature指的是什么
        if feature is not None:
            if self.mode == "concat":
                x = torch.cat((x, feature), dim=-1)
            if self.mode == "multiply":
                x = x * feature
            if self.mode == "add":
                x = x + feature
        feature = x

        linear_input_size = x.size(1)
        self.cnn.fc[0] = torch.nn.Linear(linear_input_size, 512).to(im.device)
        x = self.cnn.fc.forward(x)
        #通过定义好的元数据特征提取网络进行特征提取，并将其与图像特征进行相应的融合
        if meta is not None:
            meta = self.meta_nn.forward(meta)
            if self.mode == "concat":
                x = torch.cat((x, meta), dim=-1)
            if self.mode == "multiply":
                x = x * meta
            if self.mode == "add":
                x = x + meta
        
        linear_input_size = x.size(1)
        self.classifier[1] = torch.nn.Linear(linear_input_size, 512).to(im.device)
        x = self.classifier.forward(x)

        return x, feature

class ShallowFFNN(torch.nn.Module):
    def __init__(self, meta_features):
        super(ShallowFFNN, self).__init__()
        self.meta_features = meta_features
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(self.meta_features, 1024),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(1024, 512),
            torch.nn.ReLU(inplace=True),
            torch.nn.Dropout(p=0.25),
            torch.nn.Linear(512, 2)
        )

    def forward(self, meta):
        return self.classifier.forward(meta)


class ProbabilityFusion(torch.nn.Module):
    def __init__(self, meta_features, mode="concat", pre_trained=False, frozen=False,model_name='resnet18'):
        super(ProbabilityFusion, self).__init__()
        assert mode in ["concat", "multiply", "add"], "mode must be one of ['concat', 'multiply', 'add']"

        self.meta_features = meta_features
        self.mode = mode
        self.cnn = get_arch(model_name)
        self.meta_nn = ShallowFFNN(meta_features=self.meta_features)

        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(4, 16),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(16, 2)
        )

    def forward(self, im, feature = None, meta = None):
        x = self.cnn.forward(im)
        x = torch.sigmoid(x)
        
        if feature is not None:
            if self.mode == "concat":
                x = torch.cat((x, feature), dim=-1)
            if self.mode == "multiply":
                x = x * feature
            if self.mode == "add":
                x = x + feature
        feature = x
        
        if meta is not None:
            meta = torch.sigmoid(self.meta_nn.forward(meta))
            if self.mode == "concat":
                x = torch.cat((x, meta), dim=-1)
            if self.mode == "multiply":
                x = x * meta
            if self.mode == "add":
                x = x + meta
                
        # linear_input_size = x.size(1)
        # self.classifier[0] = torch.nn.Linear(linear_input_size, 16).to(im.device)
        x = self.classifier.forward(x)

        return x, feature

# ones = torch.rand(16, 1, 6, 64 ,64)
# meta = torch.rand(16, 5)
# meta_features = 5
# model = ProbabilityFusion(meta_features, model_name='CNN3D')
# out = model(ones, meta)
# print(out)