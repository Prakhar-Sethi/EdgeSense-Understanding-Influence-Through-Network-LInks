import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

RANDOM_STATE = 7829
np.random.seed(RANDOM_STATE)

class NetworkRankingEngine:
    
    def __init__(self, edge_data):
        self.edge_data = edge_data
        self.graph = None
        self.node_list = []
        self.metrics = {}
        
    def construct_graph(self):
        self.graph = nx.DiGraph()
        self.graph.add_edges_from([(row['Source'], row['Target']) 
                                   for _, row in self.edge_data.iterrows()])
        self.node_list = list(self.graph.nodes())
        return self.graph
    
    def calculate_pagerank(self, alpha=0.85, epsilon=1e-4, max_iterations=200):
        node_count = len(self.node_list)
        rank_vector = np.ones(node_count) / node_count
        
        adjacency = nx.adjacency_matrix(self.graph, nodelist=self.node_list).T
        out_degrees = np.array([self.graph.out_degree(n) for n in self.node_list])
        
        dangling_nodes = (out_degrees == 0)
        stochastic_matrix = adjacency.toarray().astype(float)
        
        for idx in range(node_count):
            if out_degrees[idx] > 0:
                stochastic_matrix[:, idx] /= out_degrees[idx]
        
        teleport_prob = (1 - alpha) / node_count
        iteration_count = 0
        delta_history = []
        
        for iteration_count in range(1, max_iterations + 1):
            dangling_contribution = alpha * np.sum(rank_vector[dangling_nodes]) / node_count
            
            rank_new = (alpha * stochastic_matrix @ rank_vector + 
                       teleport_prob * np.ones(node_count) + 
                       dangling_contribution * np.ones(node_count))
            
            delta = np.linalg.norm(rank_new - rank_vector, 1)
            delta_history.append(delta)
            
            if delta < epsilon:
                break
                
            rank_vector = rank_new
        
        rank_vector = rank_vector / np.sum(rank_vector)
        
        self.metrics['pagerank'] = dict(zip(self.node_list, rank_vector))
        self.metrics['pr_iterations'] = iteration_count
        self.metrics['pr_convergence'] = delta_history
        
        return self.metrics['pagerank']
    
    def calculate_hits(self, epsilon=1e-4, max_iterations=200):
        node_count = len(self.node_list)
        authority_vector = np.ones(node_count)
        hub_vector = np.ones(node_count)
        
        adjacency = nx.adjacency_matrix(self.graph, nodelist=self.node_list).toarray()
        adjacency_T = adjacency.T
        
        iteration_count = 0
        delta_history = []
        
        for iteration_count in range(1, max_iterations + 1):
            auth_new = adjacency_T @ hub_vector
            hub_new = adjacency @ authority_vector
            
            auth_norm = np.linalg.norm(auth_new, 2)
            hub_norm = np.linalg.norm(hub_new, 2)
            
            if auth_norm > 0:
                auth_new = auth_new / auth_norm
            if hub_norm > 0:
                hub_new = hub_new / hub_norm
            
            delta = (np.linalg.norm(auth_new - authority_vector, 1) + 
                    np.linalg.norm(hub_new - hub_vector, 1))
            delta_history.append(delta)
            
            if delta < epsilon:
                break
            
            authority_vector = auth_new
            hub_vector = hub_new
        
        self.metrics['authority'] = dict(zip(self.node_list, authority_vector))
        self.metrics['hub'] = dict(zip(self.node_list, hub_vector))
        self.metrics['hits_iterations'] = iteration_count
        self.metrics['hits_convergence'] = delta_history
        
        return self.metrics['authority'], self.metrics['hub']
    
    def compute_correlation_metrics(self):
        pr_values = [self.metrics['pagerank'][n] for n in self.node_list]
        auth_values = [self.metrics['authority'][n] for n in self.node_list]
        hub_values = [self.metrics['hub'][n] for n in self.node_list]
        
        spearman_pr_auth, pval_pr_auth = stats.spearmanr(pr_values, auth_values)
        spearman_pr_hub, pval_pr_hub = stats.spearmanr(pr_values, hub_values)
        spearman_auth_hub, pval_auth_hub = stats.spearmanr(auth_values, hub_values)
        
        self.metrics['correlations'] = {
            'pr_auth': (spearman_pr_auth, pval_pr_auth),
            'pr_hub': (spearman_pr_hub, pval_pr_hub),
            'auth_hub': (spearman_auth_hub, pval_auth_hub)
        }
        
        return self.metrics['correlations']

def generate_enhanced_network():
    entities = [
        'SarahChen_PhD', 'WilliamsResearch', 'QuantumAI_Lab', 'InnovateTech', 
        'DataSciencePro', 'MachineLearning_Hub', 'CloudSolutions_Inc', 
        'CyberSecure_Team', 'DevOpsExperts', 'DesignStudio_UI',
        'ProductVision_Lead', 'StartupFounders', 'VentureCapital_Group', 
        'TechJournalist', 'ComputerScience_Grad'
    ]
    
    connections = [
        ('WilliamsResearch', 'SarahChen_PhD'), ('QuantumAI_Lab', 'SarahChen_PhD'),
        ('MachineLearning_Hub', 'SarahChen_PhD'), ('TechJournalist', 'SarahChen_PhD'),
        ('ComputerScience_Grad', 'SarahChen_PhD'), ('DataSciencePro', 'SarahChen_PhD'),
        ('SarahChen_PhD', 'QuantumAI_Lab'), ('WilliamsResearch', 'QuantumAI_Lab'),
        ('MachineLearning_Hub', 'QuantumAI_Lab'), ('ComputerScience_Grad', 'QuantumAI_Lab'),
        ('DataSciencePro', 'MachineLearning_Hub'), ('SarahChen_PhD', 'DataSciencePro'),
        ('MachineLearning_Hub', 'DataSciencePro'), ('QuantumAI_Lab', 'DataSciencePro'),
        ('TechJournalist', 'SarahChen_PhD'), ('TechJournalist', 'WilliamsResearch'),
        ('TechJournalist', 'QuantumAI_Lab'), ('TechJournalist', 'CloudSolutions_Inc'),
        ('TechJournalist', 'StartupFounders'), ('TechJournalist', 'DataSciencePro'),
        ('StartupFounders', 'VentureCapital_Group'), ('StartupFounders', 'ProductVision_Lead'),
        ('VentureCapital_Group', 'StartupFounders'), ('ProductVision_Lead', 'StartupFounders'),
        ('CloudSolutions_Inc', 'DevOpsExperts'), ('DevOpsExperts', 'CloudSolutions_Inc'),
        ('CloudSolutions_Inc', 'CyberSecure_Team'), ('CyberSecure_Team', 'DevOpsExperts'),
        ('DesignStudio_UI', 'CloudSolutions_Inc'),
        ('ComputerScience_Grad', 'WilliamsResearch'), ('ComputerScience_Grad', 'MachineLearning_Hub'),
        ('ComputerScience_Grad', 'CloudSolutions_Inc'), ('ComputerScience_Grad', 'TechJournalist'),
        ('ProductVision_Lead', 'DataSciencePro'), ('ProductVision_Lead', 'DesignStudio_UI'),
        ('InnovateTech', 'SarahChen_PhD'), ('InnovateTech', 'QuantumAI_Lab'),
        ('VentureCapital_Group', 'InnovateTech'), ('MachineLearning_Hub', 'InnovateTech'),
        ('CyberSecure_Team', 'CloudSolutions_Inc'), ('DesignStudio_UI', 'ProductVision_Lead'),
    ]
    
    return pd.DataFrame(connections, columns=['Source', 'Target'])

def main():
    print("="*90)
    print(" " * 20 + "NETWORK INFLUENCE RANKING SYSTEM")
    print("="*90)
    
    print("\n[Phase 1] Generating Professional Network Dataset")
    print("-" * 90)
    
    network_df = generate_enhanced_network()
    network_df.to_csv(r"C:\Users\Prakhar\Desktop\IR_Assignment_2\outputs\network_edges.csv", index=False)
    
    print(f"Network Configuration:")
    unique_nodes = set(network_df['Source'].unique()).union(set(network_df['Target'].unique()))
    print(f"  → Total nodes: {len(unique_nodes)}")
    print(f"  → Total edges: {len(network_df)}")
    print(f"  → Network type: Directed graph (social mentions)")
    print(f"  → Random seed: {RANDOM_STATE}")
    
    print("\n[Phase 2] Initializing Ranking Engine")
    print("-" * 90)
    
    engine = NetworkRankingEngine(network_df)
    graph_obj = engine.construct_graph()
    
    density = nx.density(graph_obj)
    avg_degree = sum(dict(graph_obj.degree()).values()) / graph_obj.number_of_nodes()
    
    print(f"Graph Properties:")
    print(f"  → Density: {density:.4f}")
    print(f"  → Average degree: {avg_degree:.2f}")
    print(f"  → Weakly connected: {nx.is_weakly_connected(graph_obj)}")
    
    print("\n[Phase 3] Computing PageRank Scores")
    print("-" * 90)
    
    pagerank_scores = engine.calculate_pagerank(alpha=0.85, epsilon=0.0001)
    pr_iterations = engine.metrics['pr_iterations']
    
    print(f"PageRank Configuration:")
    print(f"  → Damping factor: 0.85")
    print(f"  → Convergence threshold: 0.0001")
    print(f"  → Iterations to converge: {pr_iterations}")
    
    top5_pr = sorted(pagerank_scores.items(), key=lambda x: x[1], reverse=True)[:5]
    print(f"\nTop 5 PageRank Leaders:")
    for rank, (entity, score) in enumerate(top5_pr, 1):
        print(f"  {rank}. {entity:<25} Score: {score:.6f}")
    
    print("\n[Phase 4] Computing HITS Authority & Hub Scores")
    print("-" * 90)
    
    authority_scores, hub_scores = engine.calculate_hits(epsilon=0.0001)
    hits_iterations = engine.metrics['hits_iterations']
    
    print(f"HITS Configuration:")
    print(f"  → Normalization method: L2 (Euclidean)")
    print(f"  → Convergence threshold: 0.0001")
    print(f"  → Iterations to converge: {hits_iterations}")
    
    top5_auth = sorted(authority_scores.items(), key=lambda x: x[1], reverse=True)[:5]
    top5_hub = sorted(hub_scores.items(), key=lambda x: x[1], reverse=True)[:5]
    
    print(f"\nTop 5 Authorities (Most Trusted):")
    for rank, (entity, score) in enumerate(top5_auth, 1):
        print(f"  {rank}. {entity:<25} Score: {score:.6f}")
    
    print(f"\nTop 5 Hubs (Most Influential Connectors):")
    for rank, (entity, score) in enumerate(top5_hub, 1):
        print(f"  {entity:<25} Score: {score:.6f}")
    
    print("\n[Phase 5] Statistical Correlation Analysis")
    print("-" * 90)
    
    correlations = engine.compute_correlation_metrics()
    
    print("Spearman Rank Correlation Results:")
    print(f"  → PageRank vs Authority: ρ = {correlations['pr_auth'][0]:.4f}, p = {correlations['pr_auth'][1]:.4f}")
    print(f"  → PageRank vs Hub:       ρ = {correlations['pr_hub'][0]:.4f}, p = {correlations['pr_hub'][1]:.4f}")
    print(f"  → Authority vs Hub:      ρ = {correlations['auth_hub'][0]:.4f}, p = {correlations['auth_hub'][1]:.4f}")
    
    print("\n[Phase 6] Generating Comprehensive Visualizations")
    print("-" * 90)
    
    fig = plt.figure(figsize=(20, 12))
    fig.suptitle('Multi-Algorithm Network Analysis Dashboard', fontsize=20, fontweight='bold', y=0.995)
    
    layout_pos = nx.spring_layout(graph_obj, k=3, iterations=80, seed=RANDOM_STATE)
    
    top5_pr_set = set([e for e, _ in top5_pr])
    top5_auth_set = set([e for e, _ in top5_auth])
    top5_hub_set = set([e for e, _ in top5_hub])
    
    ax1 = plt.subplot(2, 3, 1)
    nx.draw_networkx_edges(graph_obj, layout_pos, alpha=0.25, arrows=True, 
                          arrowsize=15, edge_color='#555555', width=1.8, ax=ax1,
                          connectionstyle='arc3,rad=0.1')
    nx.draw_networkx_nodes(graph_obj, layout_pos, node_color='#87CEEB', 
                          node_size=900, edgecolors='#00008B', linewidths=2.5, ax=ax1)
    nx.draw_networkx_labels(graph_obj, layout_pos, font_size=7, 
                           font_weight='bold', font_family='sans-serif', ax=ax1)
    ax1.set_title('Base Network Topology\n(Professional Mention Network)', 
                 fontsize=13, fontweight='bold', pad=15)
    ax1.axis('off')
    ax1.margins(0.15)
    
    ax2 = plt.subplot(2, 3, 2)
    pr_node_sizes = [pagerank_scores[node] * 18000 for node in graph_obj.nodes()]
    pr_node_colors = ['#FFD700' if node in top5_pr_set else '#FFA07A' 
                     for node in graph_obj.nodes()]
    nx.draw_networkx_edges(graph_obj, layout_pos, alpha=0.15, arrows=True, 
                          arrowsize=12, ax=ax2, connectionstyle='arc3,rad=0.1')
    nx.draw_networkx_nodes(graph_obj, layout_pos, node_color=pr_node_colors, 
                          node_size=pr_node_sizes, edgecolors='#8B0000', 
                          linewidths=2.8, ax=ax2)
    nx.draw_networkx_labels(graph_obj, layout_pos, font_size=6, ax=ax2)
    ax2.set_title(f'PageRank Distribution\n(Converged: {pr_iterations} iter, Size ∝ Score)', 
                 fontsize=13, fontweight='bold', pad=15)
    ax2.axis('off')
    ax2.margins(0.15)
    
    ax3 = plt.subplot(2, 3, 3)
    auth_node_sizes = [authority_scores[node] * 12000 for node in graph_obj.nodes()]
    auth_node_colors = ['#DC143C' if node in top5_auth_set else '#B0C4DE' 
                       for node in graph_obj.nodes()]
    nx.draw_networkx_edges(graph_obj, layout_pos, alpha=0.15, arrows=True, 
                          arrowsize=12, ax=ax3, connectionstyle='arc3,rad=0.1')
    nx.draw_networkx_nodes(graph_obj, layout_pos, node_color=auth_node_colors, 
                          node_size=auth_node_sizes, edgecolors='#00008B', 
                          linewidths=2.8, ax=ax3)
    nx.draw_networkx_labels(graph_obj, layout_pos, font_size=6, ax=ax3)
    ax3.set_title(f'HITS Authority Scores\n(Converged: {hits_iterations} iter, Size ∝ Authority)', 
                 fontsize=13, fontweight='bold', pad=15)
    ax3.axis('off')
    ax3.margins(0.15)
    
    ax4 = plt.subplot(2, 3, 4)
    hub_node_sizes = [hub_scores[node] * 12000 for node in graph_obj.nodes()]
    hub_node_colors = ['#20B2AA' if node in top5_hub_set else '#90EE90' 
                      for node in graph_obj.nodes()]
    nx.draw_networkx_edges(graph_obj, layout_pos, alpha=0.15, arrows=True, 
                          arrowsize=12, ax=ax4, connectionstyle='arc3,rad=0.1')
    nx.draw_networkx_nodes(graph_obj, layout_pos, node_color=hub_node_colors, 
                          node_size=hub_node_sizes, edgecolors='#006400', 
                          linewidths=2.8, ax=ax4)
    nx.draw_networkx_labels(graph_obj, layout_pos, font_size=6, ax=ax4)
    ax4.set_title(f'HITS Hub Scores\n(Size ∝ Hub Influence)', 
                 fontsize=13, fontweight='bold', pad=15)
    ax4.axis('off')
    ax4.margins(0.15)
    
    ax5 = plt.subplot(2, 3, 5)
    iter_range_pr = range(1, len(engine.metrics['pr_convergence']) + 1)
    iter_range_hits = range(1, len(engine.metrics['hits_convergence']) + 1)
    ax5.plot(iter_range_pr, engine.metrics['pr_convergence'], 
            'o-', linewidth=2.8, markersize=8, label='PageRank', color='#FF6347')
    ax5.plot(iter_range_hits, engine.metrics['hits_convergence'], 
            's-', linewidth=2.8, markersize=8, label='HITS', color='#4682B4')
    ax5.axhline(y=0.0001, color='#696969', linestyle='--', linewidth=2.5, 
               label='Threshold (ε=0.0001)')
    ax5.set_yscale('log')
    ax5.set_xlabel('Iteration Number', fontsize=12, fontweight='bold')
    ax5.set_ylabel('Convergence Delta (log scale)', fontsize=12, fontweight='bold')
    ax5.set_title('Algorithm Convergence Patterns', fontsize=13, fontweight='bold', pad=15)
    ax5.legend(fontsize=11, loc='upper right')
    ax5.grid(True, alpha=0.4, linestyle='--')
    
    ax6 = plt.subplot(2, 3, 6)
    top10_entities = [e for e, _ in sorted(pagerank_scores.items(), 
                                           key=lambda x: x[1], reverse=True)[:10]]
    x_positions = np.arange(len(top10_entities))
    bar_width = 0.26
    
    pr_normalized = [pagerank_scores[e] / max(pagerank_scores.values()) 
                    for e in top10_entities]
    auth_normalized = [authority_scores[e] / max(authority_scores.values()) 
                      for e in top10_entities]
    hub_normalized = [hub_scores[e] / max(hub_scores.values()) 
                     for e in top10_entities]
    
    ax6.bar(x_positions - bar_width, pr_normalized, bar_width, 
           label='PageRank', color='#FFD700', edgecolor='black', linewidth=1.2)
    ax6.bar(x_positions, auth_normalized, bar_width, 
           label='Authority', color='#DC143C', edgecolor='black', linewidth=1.2)
    ax6.bar(x_positions + bar_width, hub_normalized, bar_width, 
           label='Hub', color='#20B2AA', edgecolor='black', linewidth=1.2)
    
    ax6.set_ylabel('Normalized Score (0-1)', fontsize=12, fontweight='bold')
    ax6.set_title('Cross-Algorithm Score Comparison\n(Top 10 Entities)', 
                 fontsize=13, fontweight='bold', pad=15)
    ax6.set_xticks(x_positions)
    ax6.set_xticklabels(top10_entities, rotation=45, ha='right', fontsize=8)
    ax6.legend(fontsize=11, loc='upper right')
    ax6.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax6.set_ylim(0, 1.1)
    
    plt.tight_layout()
    plt.savefig(r"C:\Users\Prakhar\Desktop\IR_Assignment_2\outputs\enhanced_visualization.png", 
               dpi=300, bbox_inches='tight', facecolor='white')
    
    print("✓ Generated 6-panel visualization dashboard")
    
    print("\n[Phase 7] Generating Results Export")
    print("-" * 90)
    
    degree_in = dict(graph_obj.in_degree())
    degree_out = dict(graph_obj.out_degree())
    
    results_table = pd.DataFrame({
        'Entity': engine.node_list,
        'PageRank': [pagerank_scores[n] for n in engine.node_list],
        'Authority': [authority_scores[n] for n in engine.node_list],
        'Hub': [hub_scores[n] for n in engine.node_list],
        'InDegree': [degree_in[n] for n in engine.node_list],
        'OutDegree': [degree_out[n] for n in engine.node_list]
    })
    
    results_table['PR_Rank'] = results_table['PageRank'].rank(
        ascending=False, method='min').astype(int)
    results_table['Auth_Rank'] = results_table['Authority'].rank(
        ascending=False, method='min').astype(int)
    results_table['Hub_Rank'] = results_table['Hub'].rank(
        ascending=False, method='min').astype(int)
    
    results_table = results_table.sort_values('PageRank', ascending=False)
    results_table.to_csv(r"C:\Users\Prakhar\Desktop\IR_Assignment_2\outputs\complete_results.csv", index=False)
    
    print("✓ Results exported to CSV")
    
    print("\n[Phase 8] Key Findings Summary")
    print("="*90)
    
    overlap_pr_auth = top5_pr_set & top5_auth_set
    overlap_pr_hub = top5_pr_set & top5_hub_set
    
    print(f"\nAlgorithm Consensus Analysis:")
    print(f"  • PageRank ∩ Authority overlap: {len(overlap_pr_auth)}/5 entities")
    if overlap_pr_auth:
        print(f"    Shared leaders: {', '.join(sorted(overlap_pr_auth))}")
    print(f"  • PageRank ∩ Hub overlap: {len(overlap_pr_hub)}/5 entities")
    if overlap_pr_hub:
        print(f"    Shared connectors: {', '.join(sorted(overlap_pr_hub))}")
    
    print(f"\nStatistical Significance:")
    for metric, (corr, pval) in correlations.items():
        significance = "Significant" if pval < 0.05 else "Not significant"
        print(f"  • {metric}: ρ={corr:.4f}, p={pval:.4f} ({significance})")
    
    print(f"\nDomain Insights (Professional Network):")
    print(f"  → Most influential entity: {top5_pr[0][0]} (PageRank: {top5_pr[0][1]:.6f})")
    print(f"  → Top authority: {top5_auth[0][0]} (Authority: {top5_auth[0][1]:.6f})")
    print(f"  → Primary hub: {top5_hub[0][0]} (Hub: {top5_hub[0][1]:.6f})")
    
    print("\n" + "="*90)
    print(" " * 30 + "ANALYSIS COMPLETED")
    print("="*90)
    print(f"\nGenerated Files:")
    print(f"  ✓ network_edges.csv - Network structure")
    print(f"  ✓ complete_results.csv - Ranking data")
    print(f"  ✓ enhanced_visualization.png - Visual analysis")
    print(f"\nConvergence Statistics:")
    print(f"  ✓ PageRank: {pr_iterations} iterations")
    print(f"  ✓ HITS: {hits_iterations} iterations")
    print("="*90)

if __name__ == "__main__":
    main()
