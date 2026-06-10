import numpy as np
import heapq


class ROCK:
    def __init__(self, k, theta=0.5):
        self.k = k  # target number of clusters
        self.theta = theta  # similarity threshold for neighbors
        self.f_theta = (1.0 - theta) / (
            1.0 + theta
        )  # value of f(theta) function based on the source article

    # Jaccard similarity - returns list of neighbors for each point which similarity >= theta
    def _compute_jaccard_similarity(self, X):
        n = len(X)
        neighbors = {i: [] for i in range(n)}
        sizes = [len(t) for t in X]

        for i in range(n):
            for j in range(i, n):
                inter_size = len(X[i].intersection(X[j]))

                if inter_size == 0:
                    continue

                union_size = sizes[i] + sizes[j] - inter_size
                similarity = inter_size / union_size

                if similarity >= self.theta:
                    neighbors[i].append(j)
                    if i != j:
                        neighbors[j].append(i)

        return neighbors

    # Denominator of the goodness measure
    def _expected_cross_links(self, ni, nj):
        return (
            (ni + nj) ** (1 + 2 * self.f_theta)
            - ni ** (1 + 2 * self.f_theta)
            - nj ** (1 + 2 * self.f_theta)
        )

    # Goodness measure between two clusters
    def _compute_goodness(self, links, ni, nj):
        if links == 0:
            return 0.0
        expected = self._expected_cross_links(ni, nj)
        if expected == 0:
            return 0.0
        return links / expected

    # Compute the initial link matrix (number of common neighbors between two points)
    def _compute_links(self, X):
        neighbors = self._compute_jaccard_similarity(X)
        n = len(neighbors)
        links = {i: {} for i in range(n)}

        for point_k in range(n):
            k_neighbors = neighbors[point_k]
            for i in k_neighbors:
                for j in k_neighbors:
                    if i != j:
                        if j not in links[i]:
                            links[i][j] = 0
                        links[i][j] += 1

        return links

    # Main ROCK algorithm
    def fit_predict(self, X):
        n = len(X)
        link = self._compute_links(X)

        # Clusters tracking
        active_clusters = set(range(n))
        cluster_sizes = {i: 1 for i in range(n)}

        # Build local heaps for each cluster
        q = {i: [] for i in range(n)}
        for s in range(n):
            for j, links in link[s].items():
                g_val = self._compute_goodness(
                    links, cluster_sizes[s], cluster_sizes[j]
                )
                heapq.heappush(q[s], (-g_val, j))


        # Build global heap from best pairs in local heaps
        Q = []
        for s in range(n):
            if q[s]:
                max_neg_g, _ = q[s][0]
                heapq.heappush(Q, (max_neg_g, s))

        # Track cluster merges
        cluster_parent = {i: i for i in range(n)}

        next_cluster_id = n
        current_k = n

        while current_k > self.k and Q:
            # Extract max goodness pair from global heap
            _, u = heapq.heappop(Q)

            # If cluster u was already merged, skip
            if u not in active_clusters:
                continue

            # Find the best cluster to merge with u
            v = None
            while q[u]:
                _, potential_v = heapq.heappop(q[u])
                if potential_v in active_clusters and potential_v != u:
                    v = potential_v
                    break

            if v is None:
                continue

            # Merge u and v
            w = next_cluster_id
            next_cluster_id += 1

            cluster_parent[u] = w
            cluster_parent[v] = w
            cluster_parent[w] = w

            active_clusters.remove(u)
            active_clusters.remove(v)
            active_clusters.add(w)

            cluster_sizes[w] = cluster_sizes[u] + cluster_sizes[v]

            link[w] = {}
            q[w] = []

            # Iterate over all active clusters that had links with u or v
            for x in active_clusters:
                if x == w:
                    continue

                link_x_u = link[u].get(x, 0) if u in link else 0
                link_x_v = link[v].get(x, 0) if v in link else 0

                total_links = link_x_u + link_x_v

                if total_links > 0:
                    link[w][x] = total_links
                    link[x][w] = total_links

                    new_g = self._compute_goodness(
                        total_links, cluster_sizes[w], cluster_sizes[x]
                    )

                    heapq.heappush(q[w], (-new_g, x))
                    heapq.heappush(q[x], (-new_g, w))

                    # Update global heap Q with the new maximum for cluster x
                    if q[x]:
                        while q[x] and q[x][0][1] not in active_clusters:
                            heapq.heappop(q[x])
                        if q[x]:
                            heapq.heappush(Q, (q[x][0][0], x))

            # Add new cluster w to global heap Q
            if q[w]:
                heapq.heappush(Q, (q[w][0][0], w))

            # Remove u and v from link and q
            del link[u]
            del link[v]
            del q[u]
            del q[v]

            current_k -= 1

        # Map the remaining active cluster IDs sequentially to 0, 1, 2...
        final_mapping = {c_id: i for i, c_id in enumerate(active_clusters)}
        labels = np.zeros(n, dtype=int)
        for i in range(n):
            root = i
            while cluster_parent[root] != root:
                cluster_parent[root] = cluster_parent[cluster_parent[root]]
                root = cluster_parent[root]
            labels[i] = final_mapping[root]

        return labels
