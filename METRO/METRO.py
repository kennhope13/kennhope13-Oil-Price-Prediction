import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader

# 1. Đơn vị nhúng thời gian
class Temporal_Embedding_Unit(nn.Module):
    '''
    Biểu diễn dữ liệu đa biến thành vector embedding theo nhiều thang thời gian để mô hình hiểu
    - Input shape: [batch, num_features, time_steps]
    - Output: list các tensor [batch, num_features, embedding_dim]
    '''
    
    def __init__(self, num_experts, embedding_dim, scales):
        super().__init__()
        
        self.num_experts = num_experts
        self.embedding_dim = embedding_dim
        self.scales = scales
        
        self.scale_convs = nn.ModuleList([
            nn.Conv1d(in_channels=1, out_channels=embedding_dim, kernel_size=k)
            for k in scales
        ])
        
    def forward(self, expert_data):
        # Expert Data Shape: [batch, num_expect, time_step]
        
        scale_outputs = []
        for conv_layer in self.scale_convs:
            expert_report_cards = []
            # Duyệt qua từng đặc trưng để tạo thẻ báo cáo riêng
            for i in range(self.num_experts):
                # Lấy dữ liệu của 1 đặc trưng: shape [batch, 1, days]
                single_feature = expert_data[:, i:i+1, :]
                
                # Tạo thẻ báo cáo cho đặc trưng này: shape [batch, embedding_dim, new_len]
                report = conv_layer(single_feature)
                
                # Lấy thông tin ở bước thời gian cuối cùng: shape [batch, embedding_dim]
                expert_report_cards.append(report[:, :, -1])
            
            # Ghép các thẻ báo cáo của tất cả đặc trưng lại
            # Shape: [batch, num_experts, embedding_dim]
            full_report = torch.stack(expert_report_cards, dim=1)
            scale_outputs.append(full_report)
            
        return scale_outputs

class Graph_Update_Unit(nn.Module):
    '''
    Mục đích:
    - Học mối quan hệ giữa các node (đặc trưng hoặc khu vực) thông qua ma trận kề có thể học được.
    - Cho phép các node trao đổi thông tin với nhau, sau đó dùng GRU để cập nhật biểu diễn của từng node.
    - Tổng hợp các quan hệ không gian (spatial dependencies) vào vector biểu diễn cuối cùng.

    Đầu vào:
    - report_vector: tensor biểu diễn từng node sau bước Temporal Embedding
                     shape: [batch_size, num_nodes, embedding_dim]

    Đầu ra:
    - updated_opinions: tensor chứa vector biểu diễn mới của từng node
                        shape: [batch_size, num_nodes, embedding_dim]
    '''
    def __init__(self, num_nodes, embedding_dim):
        super().__init__()
        
        #Ma trận kề có thể học được (learnable adjacency matrix)
        # Mỗi phần tử A[i, j] biểu diễn mức độ ảnh hưởng của node j đến node i.
        self.adj_matrix = nn.Parameter(torch.randn(num_nodes, num_nodes))
        
        # Cổng GRU: cập nhật biểu diễn của mỗi node
        # Sau khi các node nhận thông tin từ hàng xóm, GRU giúp tích hợp thông tin mới (message passing)
        self.update_gate = nn.GRU(embedding_dim, embedding_dim, batch_first=True)
        
    def forward(self, report_vector):
        # report_vector: [batch, num_nodes, embedding_dim]

        # Lan truyền thông tin giữa các node dựa trên ma trận kề:
        # aggregated_message[i] = tổng hợp thông tin từ các node khác dựa trên trọng số trong adj_matrix
        # Shape sau phép nhân: [batch, num_nodes, embedding_dim]
        aggregated_message = torch.matmul(self.adj_matrix, report_vector)
        
        # Cập nhật lại biểu diễn node qua GRU:
        # GRU sẽ học cách kết hợp thông tin gốc và thông tin từ hàng xóm để tạo vector biểu diễn mới
        # Kết quả giữ nguyên kích thước node ban đầu.
        updated_opinions, _ = self.update_gate(aggregated_message)
        
        return updated_opinions
    
# 3. Lớp hợp nhất các scale (Cross Scale Fusion)
class Cross_Scale_Fusion_Unit(nn.Module):
    '''
    Vai trò:
        - Là "Đại Sảnh Họp Chung" nơi tổng hợp thông tin từ tất cả các tầm nhìn thời gian khác nhau
          (ngắn hạn, trung hạn, dài hạn).
        - Mỗi scale trước đó cung cấp một "bản tóm tắt" riêng cho từng node.
        - Lớp này hợp nhất toàn bộ các bản tóm tắt để tạo ra một biểu diễn tổng hợp thống nhất.

    Đầu vào:
        - updated_opinions: danh sách gồm các tensor, mỗi tensor có shape [batch_size, num_nodes, embedding_dim]
          → tương ứng với kết quả của từng scale sau khi qua Graph_Update_Unit.

    Cách hoạt động:
        1. Ghép các vector biểu diễn từ mọi scale lại với nhau theo chiều embedding.
           (mỗi node sẽ có embedding_dim * num_scales chiều).
        2. Dùng lớp Linear để nén lại thành embedding_dim duy nhất, giúp mô hình học cách
           chọn lọc và pha trộn thông tin từ các scale.

    Đầu ra:
        - fused_opinion: tensor biểu diễn cuối cùng sau khi hợp nhất các scale.
          Shape: [batch_size, num_nodes, embedding_dim]
    '''
    def __init__(self, num_nodes, embedding_dim, num_scales):
        super().__init__()
        
        # Lớp Linear dùng để học cách kết hợp thông tin từ nhiều scale
        # Đầu vào: embedding_dim * num_scales → Đầu ra: embedding_dim
        self.fusion_layer = nn.Linear(embedding_dim * num_scales, embedding_dim)
        self.num_nodes = num_nodes
            
    def forward(self, updated_opinions):
        # updated_opinions: list các tensor [batch, num_nodes, embedding_dim]
        
        # Ghép tất cả các embedding từ nhiều scale thành một vector lớn cho từng node
        concatenated_opinions = torch.cat(updated_opinions, dim=2)  # [batch, num_nodes, embedding_dim * num_scales]
            
        # Học cách trộn thông tin giữa các scale để tạo ra biểu diễn thống nhất
        fused_opinion = self.fusion_layer(concatenated_opinions)     # [batch, num_nodes, embedding_dim]
        
        return fused_opinion

    
# 4. Mô hình tổng thể METRO
class MetroForecastingModel(nn.Module):
    def __init__(self, params):
        super().__init__()
        print('Khởi tạo mô hình METRO...')

        self.p = params

        # ============================================================
        # (1) Khối nhúng dữ liệu thời gian (Temporal Embedding Unit)
        #     → Biến chuỗi thời gian đầu vào thành các vector đặc trưng
        #       ở nhiều tỉ lệ (multi-scale) khác nhau.
        # ============================================================
        self.temporal_embedding = Temporal_Embedding_Unit(
            self.p['nodes_num'], 
            self.p['embedding_dim'], 
            self.p['scales']
        )

        # ============================================================
        # (2) Các tầng xử lý chính (Model Layers)
        #     Mỗi tầng gồm:
        #       - Nhiều Graph_Update_Unit: cập nhật thông tin theo từng scale
        #       - Cross_Scale_Fusion_Unit: hợp nhất thông tin giữa các scale
        # ============================================================
        self.model_layers = nn.ModuleList()
        for _ in range(self.p['num_layers']):
            scale_update_units = nn.ModuleList([
                Graph_Update_Unit(
                    self.p['nodes_num'], 
                    self.p['embedding_dim']
                ) for _ in self.p['scales']
            ])
            
            fusion_unit = Cross_Scale_Fusion_Unit(
                self.p['nodes_num'], 
                self.p['embedding_dim'], 
                len(self.p['scales'])
            )

            self.model_layers.append(nn.ModuleDict({
                'update_units': scale_update_units,
                'fusion_unit': fusion_unit
            }))

        # ============================================================
        # (3) Lớp dự báo cuối cùng (Prediction Layer)
        #     → Biến embedding cuối cùng thành giá trị dự báo tương lai.
        # ============================================================
        self.prediction_layer = nn.Linear(
            self.p['embedding_dim'] * self.p['nodes_num'], 
            self.p['forecast_length'] * self.p['num_outputs']
        )

        print('Xây dựng mô hình METRO thành công.')

    def forward(self, history_data):
        # ------------------------------------------------------------
        # Đầu vào: history_data có dạng [batch, time_steps, features]
        # Chuyển trục thành [batch, features, time_steps] để dùng Conv1D.
        # ------------------------------------------------------------
        history_data = history_data.permute(0, 2, 1)
        
        # ------------------------------------------------------------
        # (1) Nhúng dữ liệu thời gian ở nhiều tỉ lệ (multi-scale)
        # Kết quả: danh sách các tensor đặc trưng theo từng scale.
        # ------------------------------------------------------------
        current_states = self.temporal_embedding(history_data)
        
        # ------------------------------------------------------------
        # (2) Qua từng tầng xử lý (graph + fusion)
        # Mỗi tầng gồm:
        #    - Cập nhật thông tin không gian (Graph_Update_Unit)
        #    - Hợp nhất thông tin giữa các scale (Cross_Scale_Fusion_Unit)
        # ------------------------------------------------------------
        for layer in self.model_layers:
            post_update_states = []

            # Cập nhật từng scale bằng Graph_Update_Unit
            for i, update_unit in enumerate(layer['update_units']):
                new_state = update_unit(current_states[i])
                post_update_states.append(new_state)
            
            # Hợp nhất tất cả các scale bằng Cross_Scale_Fusion_Unit
            current_states_fused = layer['fusion_unit'](post_update_states)

            # Kết quả hợp nhất được sao chép cho các scale ở tầng tiếp theo
            current_states = [current_states_fused] * len(self.p['scales'])

        # ------------------------------------------------------------
        # (3) Dự báo cuối cùng
        # Lấy embedding hợp nhất cuối cùng → flatten → Linear layer
        # ------------------------------------------------------------
        final_state = current_states[0]
        flatten_state = final_state.reshape(final_state.shape[0], -1)
        prediction = self.prediction_layer(flatten_state)
        
        # Đưa kết quả về dạng [batch, forecast_length, num_outputs]
        prediction = prediction.view(
            -1, 
            self.p['forecast_length'], 
            self.p['num_outputs']
        )
        
        return prediction
