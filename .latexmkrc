use Cwd 'abs_path';
use File::Basename 'dirname';

my $root = abs_path('.');
while ($root ne '/' && !-f "$root/.latexmkrc") {
    $root = dirname($root);
}
if (!-f "$root/.latexmkrc") {
    $root = dirname(abs_path(__FILE__));
}

$pdf_mode = 1;
$do_cd = 1;

$pdflatex = 'pdflatex -interaction=nonstopmode -file-line-error -synctex=1 %O %S';
$xelatex  = 'xelatex  -interaction=nonstopmode -file-line-error -synctex=1 %O %S';
$lualatex = 'lualatex -interaction=nonstopmode -file-line-error -synctex=1 %O %S';

for my $var ('TEXINPUTS', 'BIBINPUTS', 'BSTINPUTS') {
    my $cur = $ENV{$var} // '';
    $ENV{$var} = ".:$root//:$cur";
}

$clean_ext .= ' synctex.gz fls fdb_latexmk nav snm vrb run.xml bbl bcf';
