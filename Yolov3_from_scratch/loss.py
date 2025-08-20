import torch
import torch.nn as nn

from utils import intersection_over_union

class YoloLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.entropy = nn.CrossEntropyLoss()
        self.sigmoid = nn.Sigmoid()

        # Constantes que irão multiplicar as losses
        self.lambda_class = 1
        self.lamda_noobj = 10
        self.lambda_obj = 1
        self.lambda_box = 10


        def forward(self, predictions, target, anchors):
            """
            :param predictions: output do modelo com shape de: (batch size, anchors on scale, grid size, grid size, 5 + num classes)
            :param target: targets em uma determinada escala com shape de: (batch size, anchors on scale, grid size, grid size, 6)
            :param anchors: anchor boxes em determinada escala com shape de: (anchors on scale, 2)
            :return: retorna a loss em determinada escala
            """

            # Checa se há objeto ou não (ignora caso target == -1)
            # Aqui checamos aonde na matriz de label tem objeto ou não
            obj = target[..., 0] == 1 # Iobj_i
            noobj = target[..., 0] == 0 # Inoobj_i

            # FOR NO OBJECT LOSS
            no_object_loss = self.bce(
                (predictions[..., 0:1][noobj]), (target[..., 0:1][noobj]),
            )

            # FOR OBJECT LOSS
            # Aqui computamos a loss para as celulas e anchor boxes que possuem um objeto
            # Primeiro vamos dar um reshape para permitir a multiplicacao da matriz
            anchors = anchors.reshape(1, 3, 1, 1, 2)
            # Converte os outputs do modelo para bounding boxes
            box_preds = torch.cat([self.sigmoid(predictions[..., 1:3]), torch.exp(predictions[3:5]) * anchors], dim=-1)
            # O target para a predição de objeto deve ser o iou da pred bounding box e target bbox
            ious = intersection_over_union(box_preds[obj], target[..., 1:5][obj]).detach()
            # Incluir apenas a loss para as celulas aonde tem um objeto
            object_loss = self.bce((predictions[..., 0:1][obj]), (ious * target[..., 0:1][obj]))

            # FOR BOX COORDINATES
            # Aplica sigmoid para x, y para converter em bboxes
            predictions[..., 1:3] = self.sigmoid(predictions[..., 1:3])
            # Para otiumizar o gradient flow, convertemos o width e height do target para a mesma forma das predições
            target[..., 3:5] = torch.log(
                (1e-16 + target[..., 3:5] / anchors)
            )
            # Computa mse loss para as bboxes
            box_loss = self.mse(predictions[..., 1:5][obj], target[..., 1:5][obj])

            # FOR CLASS LOSS
            # Aqui apenas aplicamos coss entropy loss como de costume
            class_loss = self.entropy(
                (predictions[..., 5:][obj]), (target[..., 5][obj].long()),
            )

            return (
                self.lambda_box * box_loss
                + self.lambda_noobj * no_object_loss
                + self.lambda_obj * object_loss
                + self.lambda_class * class_loss
            )


