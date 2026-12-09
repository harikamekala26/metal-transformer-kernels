uint row = threadgroup_position_in_grid.x, lane = thread_position_in_threadgroup.x;
uint first = row*SPLITS;
float maximum = -INFINITY;
for (uint p=0; p<SPLITS; ++p) maximum=max(maximum,stats[(first+p)*2]);
for (uint d=lane; d<D; d+=32) {
    float sum=0, mass=0;
    for (uint p=0; p<SPLITS; ++p) {
        float local_mass=stats[(first+p)*2+1];
        if (local_mass>0) {
            float w=exp(stats[(first+p)*2]-maximum);
            sum+=w*partial[(first+p)*D+d];
            mass+=w*local_mass;
        }
    }
    out[row*D+d]=mass ? sum/mass : 0.f;
}
