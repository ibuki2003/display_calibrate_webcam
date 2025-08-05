{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  packages = [
    (pkgs.python3.withPackages (ps: with ps; [
      numpy
      matplotlib
      (opencv4.override {
        enableGtk2 = true;
        enableGtk3 = true;
      })
    ]))
  ];
  buildInputs = [];
}
