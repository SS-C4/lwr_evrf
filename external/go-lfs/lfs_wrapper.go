package main

import (
	"C"
	"math/big"

	"github.com/txaty/lfs"
)

//export lfs_solve
func lfs_solve(nstr string) *C.char {
	// Create a new solver with default options.
	solver := lfs.NewSolver()

	// Parse the input number.
	nBig, ok := new(big.Int).SetString(nstr, 10)
	if !ok {
		return C.CString("invalid input")
	}

	// Compute the four-square representation.
	res := solver.Solve(nBig)

	return C.CString(res.String())
}

func main() {}
