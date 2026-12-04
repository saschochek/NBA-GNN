import torch

def graph2LineGraph(x, edge_index, edge_attr, *, allow_leaf_reversals=True):
    lg_node_attr_edge = edge_attr
    lg_node_attr_node = x[edge_index.T]
    lg_node_attr = torch.cat([lg_node_attr_edge, lg_node_attr_node[:, 0, :], lg_node_attr_node[:, 1, :]], dim=1)
    
    # NOTE: line graph edge index
    lg_node_idx = edge_index.T
    lg_edge_idx_mask = torch.nonzero(
        (lg_node_idx[:, 1, None] == lg_node_idx[:, 0]) &
        (lg_node_idx[:, 0, None] != lg_node_idx[:, 1])
    )
    lg_edge_idx = lg_node_idx[lg_edge_idx_mask]
    
    # NOTE: line graph edge attributes
    lg_edge_attr_node = x[lg_edge_idx[:, 0, 1]]
    edgeStartMask = lg_edge_idx_mask[:, 0]
    edgeEndMask = lg_edge_idx_mask[:, 1]
    lg_edge_attr_start = edge_attr[edgeStartMask]
    lg_edge_attr_end = edge_attr[edgeEndMask]
    lg_edge_attr = torch.cat([lg_edge_attr_node, lg_edge_attr_start, lg_edge_attr_end], dim=1)
    
    if not allow_leaf_reversals:
        return lg_node_attr, lg_edge_idx_mask, lg_edge_attr, x.size(0), lg_node_idx

    # Allow a reversal only when the incoming edge reaches a leaf.
    source, target = edge_index
    degree = torch.bincount(source, minlength=x.size(0))
    incoming = (degree[target] == 1).nonzero(as_tuple=True)[0]
    reverse = ((target[incoming, None] == source) &
               (source[incoming, None] == target))
    incoming_index, outgoing = reverse.nonzero(as_tuple=True)
    incoming = incoming[incoming_index]
    reversal_edges = torch.stack([incoming, outgoing], dim=1)

    lg_edge_idx_mask = torch.cat([lg_edge_idx_mask, reversal_edges], dim=0)
    reversal_attr = torch.cat([
        x[target[incoming]], edge_attr.new_zeros((incoming.numel(), 2 * edge_attr.size(1)))
    ], dim=1)
    lg_edge_attr = torch.cat([lg_edge_attr, reversal_attr], dim=0).to(torch.int64)
    
    org_graph_size = x.shape[0]
    lg_node_idx = edge_index.T
    
    return lg_node_attr, lg_edge_idx_mask, lg_edge_attr, org_graph_size, lg_node_idx
