/*
  Copyright (C) 2018,2019 Carlo de Falco
  This software is distributed under the terms
  the terms of the GNU/GPL licence v3
*/


#include <bim_distributed_vector.h>

#include <cassert>
#include <iostream>

binary_operator replace_op =
  [] (const double & x, const double & y)
{
  return x;
};

binary_operator max_op =
  [] (const double & x, const double & y)
{
  return std::max (x, y);
};

void
distributed_vector::ghost_csr ()
{

  ghosts.prc_ptr.assign (this->mpisize + 1, 0);
  ghosts.rank_nnz.assign (this->mpisize, 0);
  ghosts.row_ind.clear();
  ghosts.row_ind.reserve (non_local_data.size ());
  ghosts.a.clear();
  ghosts.a.reserve (non_local_data.size ());

    
  int irank = 0;
  for (auto ii = non_local_data.begin ();
       (ii != non_local_data.end ())
         && irank < mpisize;
       ++ii)
    {
        
      while (! is_owned (ii->first, irank)) ++irank;

      (ghosts.rank_nnz[irank])++;
      ghosts.row_ind.push_back (ii->first);
      ghosts.a.push_back (ii->second);
        
    }    
    
  for (int ii = 0; ii < mpisize; ++ii)
    ghosts.prc_ptr[ii+1] = ghosts.prc_ptr[ii] +
      ghosts.rank_nnz[ii];
    
}

void
distributed_vector::ghost_csr_update ()
{
  int ind = 0;
  for (auto ii = non_local_data.begin ();
       ii != non_local_data.end ();
       ++ii)
    ghosts.a[ind++] = (ii->second);
}

distributed_vector::distributed_vector (int owned_count_)
  : mpirank (0), mpisize (1), owned_count (owned_count_), mapped (false)
{
  owned_data.assign (owned_count, .0);

  ranges.assign (2, 0);
  ranges[1] = owned_count;

  is = 0;
  ie = owned_count;
}


distributed_vector::distributed_vector (int is_, int ie_)
  : mpirank (0), mpisize (1), is (is_), ie (ie_), mapped (false)
{
  owned_data.assign (ie - is, .0);

  ranges.assign (2, 0);
  ranges[1] = ie;

  owned_count = ie - is;
}

double&
distributed_vector::operator() (int idx)
{
  assert ((idx >= 0) && (idx < this->ranges.back ()));
    
  return is_owned (idx)
    ? owned_data[idx-is]
    : non_local_data[idx];
    
}
  
const double&
distributed_vector::operator() (int idx) const
{
  assert ((idx >= 0) && (idx < this->ranges.back ()));
    
  return is_owned (idx)
    ? owned_data[idx-is]
    : non_local_data.at (idx);
}
  
void
distributed_vector::remap ()
{
  mapped = true;
}

void
distributed_vector::assemble (const binary_operator & binary_op)
{
  if (! mapped)
    remap ();
}

void
distributed_vector::clear_non_local ()
{
  non_local_data.clear ();
  
  ghosts.prc_ptr.clear ();
  ghosts.row_ind.clear ();
  ghosts.rank_nnz.clear ();
  ghosts.a.clear ();
  
  mapped = false;
}

std::ostream&
operator<< (std::ostream &stream,
            const distributed_vector& dv)
{

  auto ii = dv.non_local_data.begin ();
  stream << "non_local_data : " << std::endl;
  for (;
       (ii != dv.non_local_data.end ())
         && (ii->first < dv.is);
       ++ii)
    stream << "idx = " << ii->first << " val = "
           << ii->second << std::endl;

  stream << "owned_data : " << std::endl;
  int jj = dv.is;
  for (auto kk : dv.owned_data)
    stream << "idx = " << jj++ << " val = "
           << kk << std::endl;

  stream << "non_local_data : " << std::endl;
  for (;
       (ii != dv.non_local_data.end ());
       ++ii)
    stream << "idx = " << ii->first << " val = "
           << ii->second << std::endl;
  return stream;
}

distributed_vector
operator * (distributed_sparse_matrix& M, const distributed_vector& x)
{
  distributed_vector y (x.get_range_start (), x.get_range_end ());
  distributed_vector X (x.get_range_start (), x.get_range_end ());
  X.get_owned_data () = x.get_owned_data ();
  for (auto ir = M.range_start (); ir < M.range_end (); ++ir) {
    for (auto jc = M[ir].begin (); jc != M[ir].end (); ++jc) {
      X(M.col_idx (jc)) += 0.;
    }
  }
  
  X.assemble (replace_op);
  for (auto ir = M.range_start (); ir < M.range_end (); ++ir) {
    for (auto jc = M[ir].begin (); jc != M[ir].end (); ++jc) {
      y(ir) += M.col_val (jc) * X[M.col_idx (jc)];
    }
  }
  return y;
}


distributed_vector
operator * (sparse_matrix& M, const distributed_vector& x)
{
  distributed_vector y (x.get_range_start (), x.get_range_end ());
  sparse_matrix::col_iterator j;
  for (unsigned int i = 0; i < M.size (); ++i)
    if (M[i].size ())
      for (j = M[i].begin (); j != M[i].end (); ++j)
        if (M.col_val (j) != 0)
          y[i] += M.col_val (j) * x[M.col_idx (j)];

  return y;
}

