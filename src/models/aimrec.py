# coding: utf-8

import os
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HANConv, HGTConv
from torch_geometric.data import HeteroData
from torch_geometric.nn.attention import PerformerAttention

from common.abstract_recommender import GeneralRecommender
from utils.utils import build_sim, build_knn_normalized_graph


def compute_normalized_adj(adj):
    degrees = np.array(adj.sum(axis=1)).flatten()
    degrees[degrees == 0] = 1
    D_inv_sqrt = sp.diags(np.power(degrees, -0.5), format='coo')
    return D_inv_sqrt @ adj @ D_inv_sqrt


def scipy_to_torch_sparse(scipy_sparse):
    scipy_sparse = scipy_sparse.tocoo().astype(np.float32)

    indices = torch.LongTensor(np.array([scipy_sparse.row, scipy_sparse.col]))
    values = torch.from_numpy(scipy_sparse.data)
    shape = torch.Size(scipy_sparse.shape)

    return torch.sparse_coo_tensor(indices, values, shape)


class AIMRec(GeneralRecommender):
    def get_ei(self, matrix):
        row = matrix.row
        col = matrix.col
        return torch.LongTensor(np.array([row, col]))

    def __init__(self, config, dataset):
        super(AIMRec, self).__init__(config, dataset)

        self.embedding_dim = config['embedding_size']
        self.feat_embed_dim = config['feat_embed_dim']
        self.cf_model = config['cf_model']
        self.n_mm_layer = config['n_mm_layers']
        self.n_ui_layers = config['n_ui_layers']
        self.ifa = config['ifa']
        self.cma_l = config['cma_l']
        self.cma_g = config['cma_g']
        self.uig = config['uig']
        self.iig = config['iig']
        self.tau = 0.2

        self.n_nodes = self.n_users + self.n_items

        # load dataset info
        self.interaction_matrix = dataset.inter_matrix(form='coo').astype(np.float32)
        self.adj = self.scipy_matrix_to_sparse_tenser(self.interaction_matrix, torch.Size((self.n_users, self.n_items)))

        # init user and item ID embeddings
        self.user_embedding = nn.Parameter(nn.init.xavier_uniform_(torch.zeros(self.n_users, self.embedding_dim)))
        self.item_id_embedding = nn.Parameter(nn.init.xavier_uniform_(torch.zeros(self.n_items, self.embedding_dim)))

        self.lin_vt = nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        self.deg_arr, self.norm_adj2 = self.get_norm_adj_mat2()
        self.num_inters, self.norm_adj = self.get_norm_adj_mat()
        self.num_inters = torch.FloatTensor(1.0 / (self.num_inters + 1e-7)).to(self.device)

        # load item modal features and define hyperedges embeddings
        if self.v_feat is not None:
            self.v_lin = nn.Linear(self.v_feat.shape[1], self.feat_embed_dim)
            self.v_lin2 = nn.Linear(self.v_feat.shape[1], self.feat_embed_dim)
        if self.t_feat is not None:
            self.t_lin = nn.Linear(self.t_feat.shape[1], self.feat_embed_dim)
            self.t_lin2 = nn.Linear(self.t_feat.shape[1], self.feat_embed_dim)
        self.attn_v = PerformerAttention(self.feat_embed_dim, 1)
        self.attn_t = PerformerAttention(self.feat_embed_dim, 1)

        self.sparse = True
        self.image_knn_k = self.text_knn_k = 10
        dataset_path = os.path.abspath(config['data_path'] + config['dataset'])
        image_adj_file = os.path.join(dataset_path, 'image_adj_{}_{}.pt'.format(self.image_knn_k, self.sparse))
        text_adj_file = os.path.join(dataset_path, 'text_adj_{}_{}.pt'.format(self.text_knn_k, self.sparse))
        if self.v_feat is not None:
            if os.path.exists(image_adj_file):
                image_adj = torch.load(image_adj_file)
            else:
                image_adj = build_sim(self.v_feat.detach())
                image_adj = build_knn_normalized_graph(image_adj, topk=self.image_knn_k, is_sparse=self.sparse, norm_type='sym')
                torch.save(image_adj, image_adj_file)
            self.image_original_adj = image_adj.to(self.device)

        if self.t_feat is not None:
            if os.path.exists(text_adj_file):
                text_adj = torch.load(text_adj_file)
            else:
                text_adj = build_sim(self.t_feat.detach())
                text_adj = build_knn_normalized_graph(text_adj, topk=self.text_knn_k, is_sparse=self.sparse, norm_type='sym')
                torch.save(text_adj, text_adj_file)
            self.text_original_adj = text_adj.to(self.device)

    def scipy_matrix_to_sparse_tenser(self, matrix, shape):
        row = matrix.row
        col = matrix.col
        i = torch.LongTensor(np.array([row, col]))
        data = torch.FloatTensor(matrix.data)
        return torch.sparse.FloatTensor(i, data, shape).to(self.device)

    def get_norm_adj_mat2(self):
        mat = self.interaction_matrix
        nz_pos = np.hstack(
            (
                np.array([mat.row, mat.col + self.n_users]),
                np.array([mat.col + self.n_users, mat.row]),
            )
        )
        A = sp.coo_matrix(
            (np.ones(mat.nnz * 2), (nz_pos[0], nz_pos[1])),
            shape=(self.n_users + self.n_items, self.n_users + self.n_items),
            dtype=np.float32,
        )
        deg_arr = (A > 0).sum(axis=1)
        norm_adj = compute_normalized_adj(A)
        return torch.tensor(deg_arr).to(self.device), scipy_to_torch_sparse(norm_adj).to(self.device)

    def get_norm_adj_mat(self):
        A = sp.dok_matrix((self.n_nodes, self.n_nodes), dtype=np.float32)
        inter_M = self.interaction_matrix
        inter_M_t = self.interaction_matrix.transpose()
        data_dict = dict(zip(zip(inter_M.row, inter_M.col + self.n_users), [1] * inter_M.nnz))
        data_dict.update(dict(zip(zip(inter_M_t.row + self.n_users, inter_M_t.col), [1] * inter_M_t.nnz)))
        A._update(data_dict)
        # norm adj matrix
        sumArr = (A > 0).sum(axis=1)
        # add epsilon to avoid Devide by zero Warning
        diag = np.array(sumArr.flatten())[0] + 1e-7
        diag = np.power(diag, -0.5)
        D = sp.diags(diag)
        L = D * A * D
        # covert norm_adj matrix to tensor
        L = sp.coo_matrix(L)
        return sumArr, self.scipy_matrix_to_sparse_tenser(L, torch.Size((self.n_nodes, self.n_nodes)))

    def ide(self):
        '''ID embedding'''
        if self.cf_model == 'mf':
            cge_embs = torch.cat((self.user_embedding, self.item_id_embedding), dim=0)
        if self.cf_model == 'lightgcn':
            ego_embeddings = torch.cat((self.user_embedding, self.item_id_embedding), dim=0)
            cge_embs = [ego_embeddings]
            for _ in range(self.n_ui_layers):
                ego_embeddings = torch.sparse.mm(self.norm_adj, ego_embeddings)
                cge_embs += [ego_embeddings]
            cge_embs = torch.stack(cge_embs, dim=1)
            cge_embs = cge_embs.mean(dim=1, keepdim=False)
        return cge_embs

    def get_uig_emb(self, modal):
        if modal == 'v':
            self.v_embs = embs = self.v_lin(self.v_feat)
        elif modal == 't':
            self.t_embs = embs = self.t_lin(self.t_feat)
        user_embs = torch.sparse.mm(self.adj, embs) * self.num_inters[: self.n_users]
        mge_feats = torch.concat([user_embs, embs], dim=0)
        for _ in range(self.n_mm_layer):
            mge_feats = torch.sparse.mm(self.norm_adj2, mge_feats)

        return mge_feats

    def get_iig_emb(self, modal):
        if modal == 'v':
            embs = torch.mul(self.item_id_embedding, self.v_lin2(self.v_feat).sigmoid())
            h = torch.sparse.mm(self.image_original_adj, embs)
        elif modal == 't':
            embs = torch.mul(self.item_id_embedding, self.t_lin2(self.t_feat).sigmoid())
            h = torch.sparse.mm(self.text_original_adj, embs)
        user_embs = torch.sparse.mm(self.adj, h)
        mge_feats = torch.concat([user_embs, embs], dim=0)

        return mge_feats

    def forward(self):
        id_embs = self.ide()
        uid_embs, iid_embs = torch.split(id_embs, [self.n_users, self.n_items], dim=0)

        all_embs = id_embs
        if self.v_feat is not None and self.t_feat is not None:
            uie_v = F.normalize(self.get_uig_emb('v'))
            uie_t = F.normalize(self.get_uig_emb('t'))
            self.v_embs_loc = uie_v[self.n_users :]
            self.t_embs_loc = uie_t[self.n_users :]
            ui_embs = uie_v + uie_t
            # all_embs = all_embs + self.uig * ui_embs

            iie_v = F.normalize(self.get_iig_emb('v'))
            iie_t = F.normalize(self.get_iig_emb('t'))
            ii_embs = iie_v + iie_t
            all_embs = all_embs + self.uig * ui_embs + self.iig * ii_embs

        u_embs, i_embs = torch.split(all_embs, [self.n_users, self.n_items], dim=0)
        return u_embs, i_embs

    def bpr_loss(self, users, pos_items, neg_items):
        pos_scores = torch.sum(torch.mul(users, pos_items), dim=1)
        neg_scores = torch.sum(torch.mul(users, neg_items), dim=1)
        bpr_loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
        return bpr_loss

    def _calc_infoNCE(self, x, y):
        norm_x = F.normalize(x, p=2, dim=1)
        norm_y = F.normalize(y, p=2, dim=1)
        mat = torch.exp(norm_x @ norm_y.T / self.tau)
        diag_elements = torch.diagonal(mat)
        row_sums = torch.sum(mat, dim=1)
        row_sums_excluding_diag = row_sums - diag_elements
        result = diag_elements / row_sums_excluding_diag
        return -torch.log(result).mean()

    def calculate_loss(self, interaction):
        ua_embeddings, ia_embeddings = self.forward()

        users = interaction[0]
        pos_items = interaction[1]
        neg_items = interaction[2]
        u_g_embeddings = ua_embeddings[users]
        pos_i_g_embeddings = ia_embeddings[pos_items]
        neg_i_g_embeddings = ia_embeddings[neg_items]

        batch_bpr_loss = self.bpr_loss(u_g_embeddings, pos_i_g_embeddings, neg_i_g_embeddings)
        norm_v = F.normalize(self.v_embs, p=2, dim=1)
        norm_t = F.normalize(self.t_embs, p=2, dim=1)
        norm_iid = F.normalize(self.item_id_embedding, p=2, dim=1)
        id_f_loss = self._calc_infoNCE(norm_v[pos_items], norm_iid[pos_items]) + self._calc_infoNCE(norm_t[pos_items], norm_iid[pos_items])

        local_modal_align_loss = self._calc_infoNCE(self.v_embs_loc[pos_items], self.t_embs_loc[pos_items])
        v_embs_glob = self.attn_v(self.v_embs.unsqueeze(0)).squeeze(0)
        t_embs_glob = self.attn_t(self.t_embs.unsqueeze(0)).squeeze(0)
        global_modal_align_loss = self._calc_infoNCE(v_embs_glob[pos_items], t_embs_glob[pos_items])
        loss = batch_bpr_loss + self.ifa * id_f_loss + self.cma_l * local_modal_align_loss + self.cma_g * global_modal_align_loss

        return loss

    def full_sort_predict(self, interaction):
        user = interaction[0]
        user_embs, item_embs = self.forward()
        scores = torch.matmul(user_embs[user], item_embs.T)
        return scores
